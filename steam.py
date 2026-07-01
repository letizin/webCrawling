"""
Steam 게임 리뷰 크롤러
====================
장르별 게임 목록을 수집하고, 각 게임의 리뷰를 수집하여 CSV로 저장합니다.

사용 예:
    python steam_review_crawler.py

또는 main() 함수의 파라미터를 수정하여 사용하세요.
"""

import time
import json
import csv
import requests
from tqdm import tqdm


HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/120.0 Safari/537.36"
}

REQUEST_DELAY = 1.5      # 요청 간 딜레이(초)
MAX_RETRIES = 3          # 최대 재시도 횟수


def _request_with_retry(url, params=None):
    """재시도 로직이 포함된 GET 요청 래퍼."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=10)
            if resp.status_code == 200:
                return resp
            else:
                print(f"  [경고] HTTP {resp.status_code} - 재시도 {attempt}/{MAX_RETRIES}")
        except requests.exceptions.RequestException as e:
            print(f"  [에러] 요청 실패: {e} - 재시도 {attempt}/{MAX_RETRIES}")

        time.sleep(REQUEST_DELAY * attempt)  # 점진적 백오프

    print(f"  [실패] 최대 재시도 횟수 초과: {url}")
    return None


def get_games_by_genre(genre, n_games):
    """
    Steam Store 검색 API를 이용해 특정 장르의 게임 목록을 수집합니다.

    Args:
        genre (str): 장르명 (예: "Action", "RPG", "Indie", "Strategy")
        n_games (int): 수집할 게임 수

    Returns:
        list[dict]: [{"appid": int, "name": str, "genre": str}, ...]
    """
    games = []
    url = "https://store.steampowered.com/api/storesearch/"

    # storesearch는 term 기반 검색이므로 장르명을 검색어로 사용하고,
    # 결과가 부족하면 search 페이지(category1=998: 게임)를 보조로 사용
    params = {
        "term": genre,
        "l": "english",
        "cc": "KR",
    }

    resp = _request_with_retry(url, params=params)
    if resp is not None:
        try:
            data = resp.json()
            for item in data.get("items", []):
                if item.get("type") != "app":
                    continue
                games.append({
                    "appid": item.get("id"),
                    "name": item.get("name"),
                    "genre": genre,
                })
                if len(games) >= n_games:
                    break
        except json.JSONDecodeError:
            print(f"  [에러] storesearch JSON 파싱 실패 (genre={genre})")

    time.sleep(REQUEST_DELAY)

    # 결과가 부족하면 search 페이지 크롤링으로 보충
    if len(games) < n_games:
        remaining = n_games - len(games)
        more_games = _search_page_games(genre, remaining)
        existing_ids = {g["appid"] for g in games}
        for g in more_games:
            if g["appid"] not in existing_ids:
                games.append(g)
                existing_ids.add(g["appid"])
            if len(games) >= n_games:
                break

    return games[:n_games]


def _search_page_games(genre, n_games):
    """
    https://store.steampowered.com/search/ 페이지를 보조 수단으로 사용해
    장르별 게임 목록(appid, name)을 수집합니다.
    """
    games = []
    url = "https://store.steampowered.com/search/results/"
    params = {
        "query": "",
        "start": 0,
        "count": max(n_games, 50),
        "category1": 998,   # 998 = Games
        "genre": genre,
        "infinite": 1,
        "cc": "KR",
        "l": "english",
    }

    resp = _request_with_retry(url, params=params)
    if resp is None:
        return games

    try:
        data = resp.json()
        html = data.get("results_html", "")
    except json.JSONDecodeError:
        return games

    # 간단한 정규식 기반 파싱 (appid, 게임명 추출)
    import re
    pattern = re.compile(
        r'data-ds-appid="(\d+)".*?<span class="title">(.*?)</span>',
        re.DOTALL
    )
    for appid_str, name in pattern.findall(html):
        games.append({
            "appid": int(appid_str),
            "name": name.strip(),
            "genre": genre,
        })
        if len(games) >= n_games:
            break

    return games


def get_reviews(appid, n_reviews, language="korean"):
    """
    appreviews API를 이용해 특정 게임의 리뷰를 수집합니다.

    Args:
        appid (int): Steam 앱 ID
        n_reviews (int): 수집할 리뷰 수
        language (str): "korean" 또는 "all"

    Returns:
        list[dict]: 리뷰 raw dict 목록
    """
    reviews = []
    cursor = "*"
    url = f"https://store.steampowered.com/appreviews/{appid}"

    while len(reviews) < n_reviews:
        num_per_page = min(100, n_reviews - len(reviews))
        params = {
            "json": 1,
            "filter": "recent",
            "language": language,
            "num_per_page": num_per_page,
            "cursor": cursor,
            "purchase_type": "all",
        }

        resp = _request_with_retry(url, params=params)
        if resp is None:
            break

        try:
            data = resp.json()
        except json.JSONDecodeError:
            print(f"  [에러] appreviews JSON 파싱 실패 (appid={appid})")
            break

        if data.get("success") != 1:
            # 비공개/삭제된 게임 등은 스킵
            break

        batch = data.get("reviews", [])
        if not batch:
            break  # 더 이상 리뷰 없음

        reviews.extend(batch)

        new_cursor = data.get("cursor")
        if not new_cursor or new_cursor == cursor:
            break  # 페이지네이션 끝
        cursor = new_cursor

        time.sleep(REQUEST_DELAY)

    return reviews[:n_reviews]


def save_to_csv(records, filepath="steam_reviews.csv"):
    """
    수집된 리뷰 레코드를 CSV로 저장합니다.

    Args:
        records (list[dict]): 저장할 레코드 목록
        filepath (str): 출력 파일 경로
    """
    if not records:
        print("[경고] 저장할 데이터가 없습니다.")
        return

    fieldnames = [
        "appid", "game_name", "genre", "review_id",
        "steamid", "review_text", "voted_up",
        "playtime", "votes_up", "timestamp",
    ]

    with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"[완료] {len(records)}개 리뷰를 '{filepath}'에 저장했습니다.")


def crawl(genres, n_games_per_genre, n_reviews_per_game, language="korean",
          output_path="steam_reviews.csv"):
    """
    전체 크롤링 파이프라인 실행.

    Args:
        genres (list[str]): 장르 리스트 (예: ["Action", "RPG", "Indie", "Strategy"])
        n_games_per_genre (int): 장르별 게임 수
        n_reviews_per_game (int): 게임당 리뷰 수
        language (str): "korean" 또는 "all"
        output_path (str): 출력 CSV 경로
    """
    all_records = []

    for genre in genres:
        print(f"\n=== 장르: {genre} - 게임 목록 수집 중 ===")
        games = get_games_by_genre(genre, n_games_per_genre)
        print(f"  -> {len(games)}개 게임 발견")

        for game in tqdm(games, desc=f"[{genre}] 리뷰 수집"):
            appid = game["appid"]
            name = game["name"]

            if not appid:
                continue

            reviews = get_reviews(appid, n_reviews_per_game, language=language)

            if not reviews:
                # 비공개/삭제 게임 또는 리뷰 없음 -> 스킵
                continue

            for r in reviews:
                author = r.get("author", {})
                all_records.append({
                    "appid": appid,
                    "game_name": name,
                    "genre": genre,
                    "review_id": r.get("recommendationid"),
                    "steamid": author.get("steamid"),
                    "review_text": (r.get("review") or "").replace("\n", " ").replace("\r", " "),
                    "voted_up": r.get("voted_up"),
                    "playtime": author.get("playtime_at_review"),
                    "votes_up": r.get("votes_up"),
                    "timestamp": r.get("timestamp_created"),
                })

            time.sleep(REQUEST_DELAY)

    save_to_csv(all_records, output_path)
    return all_records


def main():
    # ===== 사용자 설정 =====
    genres = ["Action", "RPG", "Indie", "Strategy", "Sports"]
    n_games_per_genre = 100
    n_reviews_per_game = 5000
    language = "korean"  # "korean" 또는 "all"
    output_path = "steam_reviews.csv"
    # =======================

    crawl(
        genres=genres,
        n_games_per_genre=n_games_per_genre,
        n_reviews_per_game=n_reviews_per_game,
        language=language,
        output_path=output_path,
    )


if __name__ == "__main__":
    main()
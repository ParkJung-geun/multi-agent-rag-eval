"""2주차 NLP 전처리: 공공데이터 원본 CSV(CP949)를 시군구·항목 단위 한국어 문장으로 요약해 rag/data/에 저장한다.

원본(약 118MB)은 저장소에 넣지 않았다. 사용법:
    RAG_RAW_DIR=~/rag-poc/raw .venv/bin/python -m app.rag.preprocess
"""
import collections
import os
import csv
import shutil
from pathlib import Path

RAW = Path(os.environ.get("RAG_RAW_DIR", Path.home() / "rag-poc" / "raw"))
DATA = Path(__file__).resolve().parents[2] / "rag" / "data"


def read(name):
    with open(RAW / name, encoding="cp949", newline="") as f:
        return list(csv.DictReader(f))


def to_int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def write(name, header, lines):
    out = DATA / name
    out.write_text("\n".join([header, ""] + lines) + "\n", encoding="utf-8")
    print(f"저장: {out.name} ({len(lines)}줄)")


# 1) 정류장 평균 이용량 (시군구별 요약)
def stop_usage():
    groups = collections.defaultdict(list)
    for r in read("stop_avg_usage.csv"):
        groups[(r["시도명"], r["시군구명"])].append(r)
    lines = []
    for (sido, sgg), rows in sorted(groups.items()):
        board = sum(to_int(r["평균승차이용량"]) for r in rows)
        alight = sum(to_int(r["평균하차이용량"]) for r in rows)
        transfer = sum(to_int(r["평균환승이용량"]) for r in rows)
        top = sorted(rows, key=lambda r: -to_int(r["평균승차이용량"]))[:3]
        top_txt = ", ".join(f"{r['정류장명']}({to_int(r['평균승차이용량']):,})" for r in top)
        lines.append(
            f"[{sido} {sgg}] 정류장 {len(rows):,}개. 정류장별 평균 승차 합계 {board:,}, "
            f"하차 합계 {alight:,}, 환승 합계 {transfer:,}. 승차 상위 정류장: {top_txt}."
        )
    write(
        "정류장평균이용량_2025_시군구요약.txt",
        "국토교통부 시군구별 정류장 평균이용량 요약 (2025년). 출처: 국토교통부, 교통카드 기반 집계. 단위: 명.",
        lines,
    )


# 2) 노선별 평균 이용량 (시군구별 요약)
def route_usage():
    groups = collections.defaultdict(list)
    for r in read("route_avg_usage.csv"):
        groups[(r["시도명"], r["시군구명"])].append(r)
    lines = []
    for (sido, sgg), rows in sorted(groups.items()):
        total = sum(to_int(r["평균이용량"]) for r in rows)
        top = sorted(rows, key=lambda r: -to_int(r["평균이용량"]))[:3]
        top_txt = ", ".join(f"{r['노선명']}({to_int(r['평균이용량']):,})" for r in top)
        lines.append(
            f"[{sido} {sgg}] 노선 {len(rows):,}개. 노선별 평균 이용량 합계 {total:,}. "
            f"이용량 상위 노선: {top_txt}."
        )
    write(
        "노선별평균이용량_2025_시군구요약.txt",
        "국토교통부 시군구별 노선별 평균이용량 요약 (2025년). 출처: 국토교통부, 교통카드 기반 집계. 단위: 명.",
        lines,
    )


# 3) 시군구별 대중교통 이용인원 (연간 합계)
def region_users():
    total = collections.Counter()
    days = collections.defaultdict(set)
    for r in read("transit_users_by_region.csv"):
        key = (r["시도명"], r["시군구명"])
        total[key] += to_int(r["이용인원"])
        days[key].add(r["운행일자"])
    lines = [
        f"[{sido} {sgg}] 2025년 대중교통 이용인원 합계 {total[(sido, sgg)]:,}명 (집계일 {len(days[(sido, sgg)])}일)."
        for (sido, sgg) in sorted(total)
    ]
    write(
        "대중교통이용인원_2025_시군구요약.txt",
        "국토교통부 시군구별 대중교통 이용인원 요약 (2025년). 출처: 국토교통부, 교통카드 기반 집계. 단위: 명.",
        lines,
    )


# 4) 시간대별 이용량 (시군구별, 상위 3개 시간대와 최소 시간대)
def hour_usage():
    by_region = collections.defaultdict(collections.Counter)
    for r in read("transit_users_by_hour.csv"):
        by_region[(r["시도명"], r["시군구명"])][r["시간대"]] += to_int(r["이용량"])
    lines = []
    for (sido, sgg), hours in sorted(by_region.items()):
        total = sum(hours.values())
        top = hours.most_common(3)
        low_hour, low_val = min(hours.items(), key=lambda x: x[1])
        top_txt = ", ".join(f"{h}시({v:,})" for h, v in top)
        lines.append(
            f"[{sido} {sgg}] 2025년 시간대별 총 이용량 {total:,}. 이용량 상위 시간대: {top_txt}. "
            f"가장 적은 시간대: {low_hour}시({low_val:,})."
        )
    write(
        "시간대별이용량_2025_시군구요약.txt",
        "국토교통부 시군구별 시간대별 대중교통 이용량 요약 (2025년). 출처: 국토교통부, 교통카드 기반 집계. 단위: 명.",
        lines,
    )


# 5) 교통사고 사고유형별 (행 단위 문장)
def accident_type():
    lines = []
    for r in read("accident_by_type.csv"):
        lines.append(
            f"{r['사고유형대분류']} > {r['사고유형중분류']} > {r['사고유형']}: 사고 {to_int(r['사고건수']):,}건, "
            f"사망 {to_int(r['사망자수']):,}명, 중상 {to_int(r['중상자수']):,}명, "
            f"경상 {to_int(r['경상자수']):,}명, 부상신고 {to_int(r['부상신고자수']):,}명."
        )
    write(
        "교통사고_사고유형별_2025.txt",
        "한국도로교통공단 사고유형별 교통사고 통계 (2025년). 출처: 한국도로교통공단, 교통사고분석시스템 기반.",
        lines,
    )


# 6) 교통사고 가해/피해 당사자 차종별 (행 단위 문장)
def accident_vehicle():
    lines = []
    for r in read("accident_by_vehicle.csv"):
        lines.append(
            f"가해 {r['가해당사자종']} / 피해 {r['피해당사자종']}: 사고 {to_int(r['사고건수']):,}건, "
            f"사망 {to_int(r['사망자수']):,}명, 중상 {to_int(r['중상자수']):,}명, "
            f"경상 {to_int(r['경상자수']):,}명, 부상신고 {to_int(r['부상신고자수']):,}명."
        )
    write(
        "교통사고_가해피해차종별_2025.txt",
        "한국도로교통공단 가해운전자·피해운전자 차종별 교통사고 통계 (2025년). 출처: 한국도로교통공단.",
        lines,
    )


# 7) 12세 이하 어린이 학년별 교통사고 (행 단위 문장)
def child_accident():
    lines = []
    for r in read("child_accident_by_grade.csv"):
        lines.append(
            f"{r['학년_대분류']} {r['학년']}: 사망 {to_int(r['사망자수']):,}명, 부상 {to_int(r['부상자수']):,}명."
        )
    write(
        "교통사고_12세이하어린이_2025.txt",
        "한국도로교통공단 12세 이하 어린이 학년별 교통사고 (2025년). 출처: 한국도로교통공단.",
        lines,
    )


# 8) 고속도로 휴게소 전기차 충전소 (시설별 요약)
def rest_area_chargers():
    groups = collections.OrderedDict()
    for r in read("rest_area_ev_chargers.csv"):
        key = (r["시설명"], r["시설구분"], r["설치(운영)기관"])
        g = groups.setdefault(key, collections.Counter())
        g[r["급속여부"]] += to_int(r["충전기수"])
    lines = []
    for (name, kind, operator), counts in groups.items():
        total = sum(counts.values())
        detail = ", ".join(f"{k} {v}대" for k, v in counts.items())
        lines.append(f"[{name}] 시설구분 {kind}, 운영기관 {operator}, 충전기 총 {total}대 ({detail}).")
    write(
        "휴게소_전기차충전소_2026.txt",
        "한국도로공사 휴게소 전기차 충전소 현황 (2026년 7월 기준). 출처: 한국도로공사.",
        lines,
    )


def copy_its_policy():
    shutil.copyfile(RAW / "its_policy.csv", DATA / "국토교통부_ITS정책.csv")
    print("복사: 국토교통부_ITS정책.csv")


if __name__ == "__main__":
    stop_usage()
    route_usage()
    region_users()
    hour_usage()
    accident_type()
    accident_vehicle()
    child_accident()
    rest_area_chargers()
    copy_its_policy()

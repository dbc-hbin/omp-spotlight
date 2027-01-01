"""Fuse filename evidence with the Spotlight prior within OMP's read roster."""

import math
import re
from collections import Counter
from heapq import nlargest
from typing import Final

# OMP 19.9 reserves two of its twenty reads for lexical matches.
_ROSTER: Final = 18
_CAMEL: Final = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD: Final = re.compile(r"[a-z]+[0-9]*|[가-힣]+")
_IDENTIFIER: Final = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_STOP: Final = frozenset(
    "where the is of in are for an to at how do and or what this from with when does it be which that "
    "by as on method class function implementation source file code return called value name".split()
)

# Software terms: only expand query words, never match aliases transitively.
_GROUPS: Final = (
    "config configuration setting option 설정 구성",
    "server handler request listener 서버 요청 수신",
    "client remote endpoint 클라이언트 원격",
    "network url link http 주소 링크 네트워크",
    "process subprocess worker thread pool executor 프로세스 스레드 실행기 작업자 워커",
    "queue job task scheduler 대기열 예약 큐",
    "cache memoize memoization 캐시 캐싱",
    "memory allocation allocate 메모리 할당",
    "file filesystem 파일 경로",
    "folder directory tree 폴더 디렉터리 트리",
    "output render print display 출력 표시 렌더링",
    "format formatting formatter 포맷 서식 형식",
    "text string str 텍스트 문자열",
    "read reader load input 로딩 읽기 입력",
    "write writer save persist 저장 쓰기 기록",
    "parse parser parsing 구문 파싱",
    "encode decode codec serialize serialization 인코딩 디코딩 직렬화",
    "validation validate validator check 검사 검증 확인",
    "error exception failure 오류 에러 예외 실패",
    "logging logger log 로그",
    "type typing 자료형 유형 타입",
    "convert conversion transform 변환",
    "numeric number integer int 숫자 정수 수치",
    "range interval span section 범위 구간",
    "index lookup 인덱스 조회",
    "list array vector 목록 리스트 배열",
    "dict dictionary mapping map 사전 매핑",
    "filter selection selector select choose 선택 필터",
    "query question prompt 질의 질문 쿼리",
    "search retrieval find lookup 검색 탐색 찾기",
    "keyword term 키워드 검색어",
    "score scoring rank ranking relevance similarity 점수 채점 순위 랭킹 관련도",
    "token tokenize tokenizer tokenization 토큰 토크나이저 토큰화",
    "segment split chunk window passage 분할 조각 구간 창 나누기",
    "line row 라인",
    "context history conversation session 대화 세션 문맥 컨텍스트",
    "compaction compact compress compression 축소 압축 컴팩션",
    "summary summarize brief 요약",
    "message chat transcript 대화 메시지",
    "idle inactivity timeout delay 대기 지연 유휴 시간제한",
    "permission access auth authentication 접근 권한 인증",
    "password secret credential 비밀번호 자격증명",
    "pack packed packing unpack bundle 묶음 패킹",
    "model inference predict prediction 추론 모델 예측",
    "training train fit 학습 훈련",
    "weight tensor parameter 가중치 텐서 매개변수",
    "device hardware gpu 장치 하드웨어",
    "cuda nvidia 엔비디아",
    "compiler compile build compilation 컴파일 빌드 컴파일러",
    "runtime driver loader library 런타임 드라이버 라이브러리",
    "feature activation pooling embedding 임베딩 특징 특성 활성값",
    "layer network neural attention 레이어 어텐션",
    "matrix projection multiply multiplication 행렬 투영 곱셈",
    "stats statistics statistical metric 통계 지표",
    "image png jpeg picture 이미지 그림",
    "color palette 색상 색깔",
    "field property attribute 필드 속성",
    "document docs documentation markdown 문서 도움말",
    "command cli shell bash 명령 셸",
    "run execution execute runner 실행 동작",
    "test unittest pytest testing 테스트 시험",
    "route router routing 라우팅",
    "adapter backend provider service 어댑터 공급자 서비스 백엔드",
    "storage store database db sql 저장소 데이터베이스",
    "schema table column 스키마 테이블",
    "update change edit patch 수정 변경",
    "delete remove cleanup 삭제 제거 정리",
    "version release 버전 릴리스",
    "process lifecycle terminate shutdown stop exit 종료 중지",
    "warp wavefront subgroup wave32 wave64 워프 웨이브프런트 서브그룹",
    "tile tiled tiling fragment 타일 조각화",
)


def _words(text: str) -> set[str]:
    """Keep identifier components, treating simple plurals as equivalent."""
    words = _WORD.findall(_CAMEL.sub(" ", text).lower())
    return {
        word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")) else word
        for word in words if len(word) > 1 and word not in _STOP
    }


def _aliases(query: str, terms: set[str]) -> set[str]:
    """Allow Hangul nouns with attached particles."""
    result: set[str] = set()
    for group in _GROUPS:
        words = group.split()
        if any(word in terms or (not word.isascii() and word in query) for word in words):
            result.update(words)
    # Matrix instructions are narrower than linear algebra. Require a second
    # cue for cooperative execution or tiled layout before expanding acronyms.
    if "matrix" in result and ("warp" in result or "tile" in result):
        result.update(("mma", "wmma", "mfma", "wgmma", "tensorcore"))
    return result - terms


def _path_terms(path: str) -> set[str]:
    """Include directories but not the final file extension."""
    folder, _, name = path.rpartition("/")
    return _words(folder) | _words(name.rsplit(".", 1)[0])


def _key(text: str) -> str:
    """Collapse naming conventions without losing component order or digits."""
    result = []
    for word in re.findall("[a-z0-9]+", _CAMEL.sub(" ", text).lower()):
        if word in _STOP:
            continue
        if len(word) > 5 and word.endswith("ies") and word not in ("series", "species"):
            word = word[:-3] + "y"
        elif len(word) > 5 and word.endswith(("sses", "xes", "zes", "ches", "shes")):
            word = word[:-2]
        elif len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
        result.append(word)
    return "".join(result)


def _identifiers(paths: list[str], query: str) -> list[float]:
    """Reward explicit code names, including names split across package and file."""
    keys = set()
    end = 0
    for match in _IDENTIFIER.finditer(query):
        word = match.group()
        between = query[end:match.start()].rstrip()
        if re.search(r"[_0-9]|[a-z][A-Z]|[A-Z]{2}", word) or (
            word[0].isupper() and (end or between) and not between.endswith((".", "?", "!", ":", ";"))
        ):
            keys.add(_key(word))
        end = match.end()
    keys.discard("")
    if not keys:
        return [0.0] * len(paths)
    matches = []
    for path in paths:
        *folders, name = path.split("/")
        stem = _key(name.rsplit(".", 1)[0])
        parents = [_key(part) for part in folders]
        pair = parents[-1] if parents else ""
        joined = {pair + stem, stem + pair} if pair and stem and not {pair, stem} <= keys else set()
        matches.append(({stem} & keys, set(parents) & keys, joined & keys))
    counts = [Counter(w for group in column for w in group) for column in zip(*matches)]
    return [
        math.fsum(scale * (1 + math.log((len(paths) + 1) / (freq[w] + 1)))
                  for group, freq, scale in zip(row, counts, (0.4, 0.3, 0.4), strict=True) for w in group)
        for row in matches
    ]


def _evidence(paths: list[str], query: str, prior: list[float]):
    """MLX listwise head: 256 training queries with a labeled path in the read roster."""
    terms = _words(query)
    related = _aliases(query, terms)
    parts = [_path_terms(path) for path in paths]
    counts = Counter(word for path in parts for word in path)
    rarity = {w: math.log((len(paths) + 1) / (n + 1)) for w, n in counts.items()}
    translate = not re.search("[a-zA-Z]", query) and bool(related)
    identifiers = _identifiers(paths, query)
    for i, p in enumerate(prior):
        words = parts[i]
        stem = _path_terms(paths[i].rpartition("/")[2])
        direct, aliases = words & terms, words & related
        exact = math.fsum(rarity[w] for w in direct)
        semantic = math.fsum(rarity[w] for w in aliases)
        width = max(1, len(words))
        score = (
            1.1433774 * math.log((p + 1e-9) / (1 - p + 1e-9))
            + 0.3938831 * exact + 0.2595429 * semantic
            + 0.2598924 * len(direct) + 0.2009987 * len(aliases)
            + 0.0041203 * len(stem & terms) - 0.1046176 * len(stem & related)
            + (0.0833337 * len(direct) + 0.1175390 * len(aliases)) / width
        )
        # Without a Latin identifier there can be no exact match in an English tree.
        score += identifiers[i] + (0.35 * semantic if translate else 0)
        # An unqualified module is stronger than a platform-specific variant
        # when the same concept occurs in both and the query names no platform.
        matched = stem & related
        specific = len(matched) >= 2 and all(counts[w] == 1 for w in matched) and not any(
            len(matched.intersection(group.split())) > 1 for group in _GROUPS
        )
        general = "/" not in paths[i] and not direct and any(
            counts[w] == 2 and any("/" in path and w in part for path, part in zip(paths, parts, strict=True))
            for w in matched
        )
        yield score, len(direct) + int(identifiers[i] > 0), len(aliases), specific, general, translate and matched == words


def rerank_files(items: list[str], query: str, scores: list[float]) -> list[float]:
    """Resolve the first and third slots without changing top-ten or read membership."""
    roster = nlargest(_ROSTER, range(len(scores)), key=scores.__getitem__)
    order = roster[:10]
    prior = [scores[i] for i in order]
    if len(order) < 3 or len(set(prior)) != len(order) or (len(roster) > 10 and prior[-1] == scores[roster[10]]):
        return scores
    paths = [items[i] for i in roster]
    evidence = list(_evidence(paths, query, prior))
    translated = not re.search("[a-zA-Z]", query)

    def wins(i: int, k: int) -> bool:
        value, direct, related, specific, general, full = evidence[i]
        incumbent, exact, aliases = evidence[k][:3]
        if not direct + related or prior[i] < prior[k] * 0.5:
            return False
        if specific and related > exact + aliases:
            return True
        if general and not any(evidence[0][1:3]) and prior[i] >= prior[0] * 0.5:
            return True
        if full and not exact and aliases and not evidence[k][-1]:
            return True
        if exact and (direct <= exact or direct + related < exact + 2):
            return False
        # With just one new identifier, the training hard negatives were
        # dominated by adjacent files in the same package. Require a near tie.
        if direct and direct + related == 1 and prior[i] < prior[0] * 0.95:
            return False
        if k == 0 and direct and prior[i] < prior[0] * 0.8:
            return False
        if not direct:
            if k == 0 and not translated:
                return False
            if related == 1 and (aliases or i >= 3 or not translated):
                return False
        return value > incumbent + (0.15 if k == 0 else 0.3)

    proposed = order.copy()
    challengers = sorted(range(1, len(order)), key=lambda j: evidence[j][0], reverse=True)
    # First resolve the leader. A weaker third-place challenger must never
    # evict the strongest match before it can compete for first place.
    leader = next((i for i in challengers if wins(i, 0) and (i < 3 or wins(i, 2))), 0)
    if leader:
        proposed.insert(0, proposed.pop(leader))
    if leader < 2:
        third = next((i for i in challengers if i >= 3 and wins(i, 2)), None)
        if third is not None:
            proposed[2], proposed[third] = proposed[third], proposed[2]
    if proposed == order:
        return scores
    result = scores.copy()
    for old, new in zip(order, proposed, strict=True):
        result[new] = scores[old]
    return result

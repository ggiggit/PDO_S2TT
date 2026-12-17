"""Persistent Delivery Optimization reward used in the paper.

At event ``t``, the process-quality term is computed on the longest prefix of
the current draft that survives unchanged in every later draft.  The terminal
term is sentence BLEU on the current draft.  The event action receives the
full future return ``G_t = Phi_T - Phi_{t-1}``; returns are standardized only
across the four sampled trajectories of the same utterance and event.
"""

from __future__ import annotations

import math
import re
import statistics

from sacrebleu.metrics import BLEU


LANGUAGES = {"zh", "de", "es", "ja", "fr"}
TERMINAL_HOLD_SECONDS = 2.0
FALSE_START_PENALTY = 0.05
FALSE_START_ADVANTAGE_FLOOR = 0.5
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\u31f0-\u31ff]")
_WORD = re.compile(r"\w+(?:['’-]\w+)*", re.UNICODE)
_BLEU = BLEU(effective_order=True, tokenize="none")


def units(text: object, language: str) -> tuple[str, ...]:
    """Return the language-aware content units used by the reward."""
    value = str(text)
    if language not in {"zh", "ja"}:
        return tuple(token.casefold() for token in _WORD.findall(value))
    result: list[str] = []
    word: list[str] = []

    def flush() -> None:
        token = "".join(word).strip("'’-")
        if token:
            result.append(token.casefold())
        word.clear()

    for character in value:
        if _CJK.fullmatch(character):
            flush()
            result.append(character.casefold())
        elif character.isalnum():
            word.append(character)
        elif character in "'’-" and word:
            word.append(character)
        else:
            flush()
    flush()
    return tuple(result)


def longest_common_prefix(left: tuple[str, ...], right: tuple[str, ...]) -> tuple[str, ...]:
    end = 0
    for first, second in zip(left, right):
        if first != second:
            break
        end += 1
    return left[:end]


def persistent_prefixes(drafts: list[tuple[str, ...]]) -> list[tuple[str, ...]]:
    """Eq. (1): prefix of every draft that survives all later revisions."""
    result: list[tuple[str, ...]] = [()] * len(drafts)
    survivor: tuple[str, ...] | None = None
    for index in range(len(drafts) - 1, -1, -1):
        survivor = drafts[index] if survivor is None else longest_common_prefix(
            drafts[index], survivor,
        )
        result[index] = survivor
    return result


def _lcs_length(left: tuple[str, ...], right: tuple[str, ...]) -> int:
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, target in enumerate(right, 1):
            current.append(
                previous[index - 1] + 1
                if token == target else max(previous[index], current[-1])
            )
        previous = current
    return previous[-1]


def trajectory_ledger(
    drafts: list[str],
    times: list[float],
    reference: str,
    language: str,
    *,
    leading_silence_seconds: float = 0.0,
) -> dict:
    """Compute potentials, causal rewards, and full returns for one trajectory."""
    if language not in LANGUAGES:
        raise ValueError(f"unsupported target language: {language}")
    tokenized = [units(draft, language) for draft in drafts]
    target = units(reference, language)
    if not tokenized or len(tokenized) != len(times) or not target:
        raise ValueError("a complete trajectory and non-empty reference are required")
    if any(second <= first for first, second in zip(times, times[1:])):
        raise ValueError("event times must be strictly increasing")
    if leading_silence_seconds < 0.0:
        raise ValueError("leading_silence_seconds must be non-negative")

    interval = [second - first for first, second in zip(times, times[1:])]
    nonempty_text = [bool(str(draft).strip()) for draft in drafts]
    potentials: list[float] = []
    rewards: list[float] = []
    previous = 0.0
    for event, current in enumerate(tokenized):
        survivors = persistent_prefixes(tokenized[: event + 1])
        area = 0.0
        for index in range(event):
            if times[index] <= leading_silence_seconds + 1e-6:
                score = -FALSE_START_PENALTY if nonempty_text[index] else 0.0
            elif survivors[index]:
                score = _lcs_length(survivors[index], target) / len(target)
            elif tokenized[index] and _lcs_length(tokenized[index], target) == 0:
                score = -FALSE_START_PENALTY
            else:
                score = 0.0
            area += interval[index] * score
        if times[event] <= leading_silence_seconds + 1e-6:
            terminal = -FALSE_START_PENALTY if nonempty_text[event] else 0.0
        elif not current:
            terminal = 0.0
        else:
            terminal = _BLEU.sentence_score(" ".join(current), [" ".join(target)]).score / 100.0
        potential = area + TERMINAL_HOLD_SECONDS * terminal
        rewards.append(potential - previous)
        potentials.append(potential)
        previous = potential

    returns = full_trajectory_returns(potentials)
    if not math.isclose(sum(rewards), potentials[-1], abs_tol=1e-10):
        raise RuntimeError("PDO rewards failed the telescoping identity")
    return {
        "potentials": potentials,
        "causal_rewards": rewards,
        "returns": returns,
        "objective": potentials[-1],
        "terminal": terminal,
    }


def full_trajectory_returns(potentials: list[float]) -> list[float]:
    """Eq. (3): assign each event the complete future return."""
    if not potentials:
        raise ValueError("at least one trajectory potential is required")
    return [
        potentials[-1] - (potentials[event - 1] if event else 0.0)
        for event in range(len(potentials))
    ]


def _standardize(values: list[float]) -> list[float]:
    mean = statistics.mean(values)
    variance = statistics.mean((value - mean) ** 2 for value in values)
    if variance <= 1e-16:
        return [0.0] * len(values)
    scale = math.sqrt(variance)
    return [(value - mean) / scale for value in values]


def persistent_delivery_returns(
    trajectories: list[dict],
    reference: str,
    language: str,
    *,
    leading_silence_seconds: float = 0.0,
) -> list[list[float]]:
    """Return event-wise group-relative PDO advantages for a G=4 rollout."""
    if len(trajectories) != 4:
        raise ValueError("PDO uses exactly four sampled trajectories per utterance")
    if leading_silence_seconds < 0.0:
        raise ValueError("leading_silence_seconds must be non-negative")
    ledgers = [
        trajectory_ledger(
            trajectory["drafts"],
            trajectory["times"],
            reference,
            language,
            leading_silence_seconds=leading_silence_seconds,
        )
        for trajectory in trajectories
    ]
    count = len(ledgers[0]["returns"])
    if not count or any(len(ledger["returns"]) != count for ledger in ledgers):
        raise ValueError("the four trajectories must share one non-empty event grid")
    advantages = [[0.0] * count for _ in range(4)]
    for event in range(count):
        normalized = _standardize([ledger["returns"][event] for ledger in ledgers])
        for lane in range(4):
            advantages[lane][event] = normalized[lane]
    target = units(reference, language)
    if count >= 2:
        # Never assign positive advantage to a dominated rewrite where holding
        # the previous draft yields strictly higher return and at least as high
        # current potential without adding new reference-matched LCS units.
        for lane, trajectory in enumerate(trajectories):
            drafts = trajectory["drafts"]
            times = trajectory["times"]
            tokenized_lane = [units(draft, language) for draft in drafts]
            for event in range(1, count):
                if times[event] <= leading_silence_seconds + 1e-6:
                    continue
                if advantages[lane][event] <= 0.0:
                    continue
                prev_units = tokenized_lane[event - 1]
                cur_units = tokenized_lane[event]
                if cur_units == prev_units:
                    continue
                if _lcs_length(cur_units, target) > _lcs_length(prev_units, target):
                    continue
                hold = trajectory_ledger(
                    [*drafts[:event], *([drafts[event - 1]] * (count - event))],
                    times,
                    reference,
                    language,
                    leading_silence_seconds=leading_silence_seconds,
                )
                if (
                    ledgers[lane]["returns"][event] < hold["returns"][event] - 1e-12
                    and ledgers[lane]["potentials"][event] <= hold["potentials"][event] + 1e-12
                ):
                    advantages[lane][event] = 0.0

        # Preserve negative signal for erased zero-LCS leading false starts
        # before any surviving or reference-matched speech begins.
        for lane, trajectory in enumerate(trajectories):
            times = trajectory["times"]
            tokenized_lane = [units(draft, language) for draft in trajectory["drafts"]]
            final_survivors = persistent_prefixes(tokenized_lane)
            organic_speech_started = False
            for event in range(count - 1):
                if times[event] <= leading_silence_seconds + 1e-6:
                    continue
                if organic_speech_started or not tokenized_lane[event]:
                    continue
                if final_survivors[event] or _lcs_length(tokenized_lane[event], target) > 0:
                    organic_speech_started = True
                    continue
                if not any(tokenized_lane[later] for later in range(event + 1, count)):
                    continue
                advantages[lane][event] = min(
                    advantages[lane][event], -FALSE_START_ADVANTAGE_FLOOR,
                )

    # Assign advantages directly on known leading-silence events using
    # bool(draft.strip()) (covering pure punctuation and single/final events):
    #   - all 4 silent    -> 0.0
    #   - all 4 non-empty -> -FALSE_START_ADVANTAGE_FLOOR (-0.5)
    #   - mixed           -> +0.5 for silent, -0.5 for non-empty
    for event in range(count):
        if trajectories[0]["times"][event] <= leading_silence_seconds + 1e-6:
            nonempty_flags = [
                bool(str(trajectories[lane]["drafts"][event]).strip())
                for lane in range(4)
            ]
            if not any(nonempty_flags):
                for lane in range(4):
                    advantages[lane][event] = 0.0
            elif all(nonempty_flags):
                for lane in range(4):
                    advantages[lane][event] = -FALSE_START_ADVANTAGE_FLOOR
            else:
                for lane in range(4):
                    advantages[lane][event] = (
                        -FALSE_START_ADVANTAGE_FLOOR
                        if nonempty_flags[lane]
                        else FALSE_START_ADVANTAGE_FLOOR
                    )
    return advantages

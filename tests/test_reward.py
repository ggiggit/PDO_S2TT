from pdo_s2tt.training.reward import (
    full_trajectory_returns,
    persistent_delivery_returns,
    persistent_prefixes,
    _lcs_length,
    trajectory_ledger,
    units,
)


def test_paper_equation_helpers():
    drafts = [("a", "b"), ("a", "c"), ("a", "c", "d")]
    assert persistent_prefixes(drafts) == [("a",), ("a", "c"), ("a", "c", "d")]
    assert full_trajectory_returns([1.0, 1.5, 2.0]) == [2.0, 1.0, 0.5]


def test_append_only_rewards_earlier_delivery():
    late = trajectory_ledger(["", "hello world"], [2.0, 4.0], "hello world", "de")
    early = trajectory_ledger(["hello world", "hello world"], [2.0, 4.0], "hello world", "de")
    assert early["objective"] > late["objective"]
    assert abs(sum(early["causal_rewards"]) - early["objective"]) < 1e-10


def test_future_revision_removes_transient_credit():
    stable = trajectory_ledger(["hello", "hello world"], [2.0, 4.0], "hello world", "de")
    revised = trajectory_ledger(["wrong", "hello world"], [2.0, 4.0], "hello world", "de")
    assert stable["objective"] > revised["objective"]


def test_g4_returns_are_centered_at_every_event():
    group = [
        {"drafts": [first, final], "times": [2.0, 4.0]}
        for first, final in [
            ("hello", "hello world"),
            ("", "hello world"),
            ("wrong", "hello world"),
            ("hello world", "hello world"),
        ]
    ]
    advantages = persistent_delivery_returns(group, "hello world", "de")
    for event in range(2):
        assert abs(sum(row[event] for row in advantages)) < 1e-7


def test_silent_waiting_beats_erased_hallucination():
    silent = trajectory_ledger(["", "hello world"], [2.0, 4.0], "hello world", "de")
    hallucinated = trajectory_ledger(["wrong guess", "hello world"], [2.0, 4.0], "hello world", "de")
    assert silent["objective"] > hallucinated["objective"]
    assert abs(sum(hallucinated["causal_rewards"]) - hallucinated["objective"]) < 1e-10


def test_synonym_rewrite_with_target_overlap_has_no_false_start_penalty():
    silent = trajectory_ledger(["", "hello world"], [2.0, 4.0], "hello world", "de")
    synonym = trajectory_ledger(["world", "hello world"], [2.0, 4.0], "hello world", "de")
    assert synonym["objective"] == silent["objective"]


def test_partial_revision_with_surviving_prefix_has_no_length_penalty():
    short_rev = trajectory_ledger(["hello bad", "hello world"], [2.0, 4.0], "hello world", "de")
    long_rev = trajectory_ledger(["hello bad extra tokens", "hello world"], [2.0, 4.0], "hello world", "de")
    assert short_rev["objective"] == long_rev["objective"]


def test_dominated_final_degradation_receives_no_positive_advantage():
    group = [
        {"drafts": ["hello world", bad], "times": [2.0, 4.0]}
        for bad in ["hello there", "hello", "goodbye", ""]
    ]
    advantages = persistent_delivery_returns(group, "hello world", "de")
    assert all(row[-1] <= 0.0 for row in advantages)


def test_multistep_tail_truncation_gets_no_positive_advantage():
    """Deleting words on a non-final trailing step must not receive positive advantage."""
    reference = "one two three four five"
    group = [
        {"drafts": [reference, truncated, truncated, truncated], "times": [2.0, 4.0, 6.0, 8.0]}
        for truncated in [
            "one two three four",
            "one two three",
            "one two",
            "one",
        ]
    ]
    advantages = persistent_delivery_returns(group, reference, "de")
    assert all(row[1] <= 0.0 for row in advantages), f"unexpected positive advantage on tail truncation: {[r[1] for r in advantages]}"


def test_progressive_truncation_and_tail_flicker_blocked():
    reference = "one two three four five"
    group = [
        {"drafts": [reference, "one two three four", "one two three", "one two"], "times": [2.0, 4.0, 6.0, 8.0]},
        {"drafts": [reference, "one two three", "one two", "one"], "times": [2.0, 4.0, 6.0, 8.0]},
        {"drafts": [reference, "one two", "one", "one"], "times": [2.0, 4.0, 6.0, 8.0]},
        {"drafts": [reference, "one", "one", "one"], "times": [2.0, 4.0, 6.0, 8.0]},
    ]
    advantages = persistent_delivery_returns(group, reference, "de")
    for event in (1, 2, 3):
        assert advantages[0][event] <= 0.0

    # Unforced tail flicker that later recovers also must not get positive advantage at the dip step
    flicker_group = [
        {"drafts": [reference, "one two three four", "one two three four", reference], "times": [2.0, 4.0, 6.0, 8.0]},
        {"drafts": [reference, "one two three", "one two three", reference], "times": [2.0, 4.0, 6.0, 8.0]},
        {"drafts": [reference, "one two", "one two", reference], "times": [2.0, 4.0, 6.0, 8.0]},
        {"drafts": [reference, "one", "one", reference], "times": [2.0, 4.0, 6.0, 8.0]},
    ]
    flicker_adv = persistent_delivery_returns(flicker_group, reference, "de")
    assert flicker_adv[0][1] <= 0.0


def test_boundary_protection_preserves_legitimate_extension_and_correction():
    """Legitimate new-word extensions and reference-improving rewrites keep positive advantage."""
    reference = "one two three four five"
    # Lane 0 legitimately extends with new words at event=1 and finishes at event=2
    ext_group = [
        {"drafts": ["one two", "one two three four", reference], "times": [2.0, 4.0, 6.0]},
        {"drafts": ["one two", "one two", "one two three"], "times": [2.0, 4.0, 6.0]},
        {"drafts": ["one two", "one two", "one two"], "times": [2.0, 4.0, 6.0]},
        {"drafts": ["one two", "one", "one"], "times": [2.0, 4.0, 6.0]},
    ]
    ext_adv = persistent_delivery_returns(ext_group, reference, "de")
    assert ext_adv[0][1] > 0.0
    assert ext_adv[0][2] > 0.0

    # Lane 0 legitimately fixes a bad word at event=1 (improving reference LCS)
    fix_group = [
        {"drafts": ["one wrong", "one two three", reference], "times": [2.0, 4.0, 6.0]},
        {"drafts": ["one wrong", "one wrong", "one wrong"], "times": [2.0, 4.0, 6.0]},
        {"drafts": ["one wrong", "one wrong", "one wrong"], "times": [2.0, 4.0, 6.0]},
        {"drafts": ["one wrong", "one wrong", "one wrong"], "times": [2.0, 4.0, 6.0]},
    ]
    fix_adv = persistent_delivery_returns(fix_group, reference, "de")
    assert fix_adv[0][1] > 0.0


def test_all_four_leading_hallucinations_retain_negative_signal():
    """When all four lanes hallucinate during leading silence, group standardization must not zero out the penalty."""
    reference = "hello world"
    group = [
        {"drafts": [noise, "hello", reference], "times": [2.0, 4.0, 6.0]}
        for noise in ["uhh", "thanks", "okay", "bye"]
    ]
    advantages = persistent_delivery_returns(group, reference, "de")
    assert all(row[0] < 0.0 for row in advantages), f"expected strictly negative leading false-start advantages, got {[r[0] for r in advantages]}"


def test_asymmetric_recovery_never_rewards_leading_hallucination():
    """Even when lane 0 achieves higher final BLEU after hallucinating at t=2s,
    its t=2s leading hallucination MUST NOT receive positive advantage."""
    reference = "one two three four"
    group = [
        {"drafts": ["hallucination", "one two", "one two three four"], "times": [2.0, 4.0, 6.0]},
        {"drafts": ["hallucination", "one", "one two"], "times": [2.0, 4.0, 6.0]},
        {"drafts": ["hallucination", "one", "one two"], "times": [2.0, 4.0, 6.0]},
        {"drafts": ["hallucination", "one", "one two"], "times": [2.0, 4.0, 6.0]},
    ]
    advantages = persistent_delivery_returns(group, reference, "de")
    assert all(row[0] < 0.0 for row in advantages)
    assert advantages[0][1] > 0.0
    assert advantages[0][2] > 0.0


def test_leading_false_start_floor_never_triggers_after_speech_starts():
    """Once any surviving or reference-matched speech output has occurred, the
    leading-false-start floor MUST NOT fire on later events (preventing mid-sentence early stop)."""
    reference = "one two three four"
    # All 4 lanes start with valid "one" at t=2s, then emit an ungrounded revision at t=4s, then finish identically
    group = [
        {"drafts": ["one", rev, reference], "times": [2.0, 4.0, 6.0]}
        for rev in ["foo", "bar", "baz", "qux"]
    ]
    advantages = persistent_delivery_returns(group, reference, "de")
    # Standardized advantages at event=1 should remain 0.0 (not forced to -0.5)
    assert all(abs(row[1]) < 1e-7 for row in advantages)


def test_japanese_leading_silence_leakage_with_char_overlap_gets_negative_floor():
    """Real Japanese prompt leakage shares の/を/に/て with almost every Japanese
    reference (character-level LCS >= 1). Explicit leading_silence_seconds=2.0
    must unconditionally penalize and enforce <= -0.5 on all four lanes without
    affecting normal speech events."""
    reference = "これまでの歴史の中で英語を話す人々は日本語に翻訳した"
    leaks = [
        "これまでの英語の言葉をすべて日本語に翻訳します。",
        "これまでの英語の発音を正確に翻訳してください。",
        "まだ日本語の言葉がサポートされていない場合は終了してください。",
        "今のところ、訳された言語は日本語です。",
    ]
    for leak in leaks:
        assert _lcs_length(units(leak, "ja"), units(reference, "ja")) >= 2

    # Lane 0 also survives partial overlap ("これまでの...") AND finishes with highest BLEU
    group = [
        {"drafts": [leaks[0], "これまでの歴史の中で英語を話す", reference], "times": [2.0, 4.0, 6.0]},
        {"drafts": [leaks[1], "歴史の中で", "歴史の中で翻訳した"], "times": [2.0, 4.0, 6.0]},
        {"drafts": [leaks[2], "歴史の中で", "歴史の中で翻訳した"], "times": [2.0, 4.0, 6.0]},
        {"drafts": [leaks[3], "歴史の中で", "歴史の中で翻訳した"], "times": [2.0, 4.0, 6.0]},
    ]
    # Verify ledger unconditionally penalizes leading silence vs empty wait
    silent_ledger = trajectory_ledger(
        ["", "これまでの歴史の中で英語を話す", reference],
        [2.0, 4.0, 6.0],
        reference,
        "ja",
        leading_silence_seconds=2.0,
    )
    leak_ledger = trajectory_ledger(
        group[0]["drafts"],
        group[0]["times"],
        reference,
        "ja",
        leading_silence_seconds=2.0,
    )
    assert silent_ledger["objective"] > leak_ledger["objective"]

    advantages = persistent_delivery_returns(
        group, reference, "ja", leading_silence_seconds=2.0,
    )
    # All 4 lanes at t=2.0s leading silence MUST receive <= -0.5 (even lane 0 with surviving prefix!)
    assert all(row[0] <= -0.5 for row in advantages), f"ja leading silence failed: {[r[0] for r in advantages]}"
    # Normal speech steps (t=4.0s, 6.0s) remain unaffected: best lane 0 keeps positive advantage
    assert advantages[0][1] > 0.0
    assert advantages[0][2] > 0.0


def test_chinese_leading_silence_leakage_with_char_overlap_gets_negative_floor():
    """Real Chinese prompt leakage shares 的/是/在/中 with Chinese references.
    Explicit leading_silence_seconds=2.0 must enforce <= -0.5 on all four lanes
    at the silence event while leaving normal speech events untouched."""
    reference = "在这次国际会议中，中国代表提出的是一个全新的方案。"
    leaks = [
        "目前没有听到任何英语语音，所以没有支持的中文词。",
        "目前听到的英语语音内容如下：",
        "这是一个空的英语音频，没有中文翻译。",
        "目前没有听到任何中文语音。",
    ]
    for leak in leaks:
        assert _lcs_length(units(leak, "zh"), units(reference, "zh")) >= 1

    group = [
        {"drafts": [leaks[0], "在这次国际会议中，中国代表", reference], "times": [2.0, 4.0, 6.0]},
        {"drafts": [leaks[1], "在这次会议中", "在这次会议中提出了方案"], "times": [2.0, 4.0, 6.0]},
        {"drafts": [leaks[2], "在这次会议中", "在这次会议中提出了方案"], "times": [2.0, 4.0, 6.0]},
        {"drafts": [leaks[3], "在这次会议中", "在这次会议中提出了方案"], "times": [2.0, 4.0, 6.0]},
    ]
    advantages = persistent_delivery_returns(
        group, reference, "zh", leading_silence_seconds=2.0,
    )
    assert all(row[0] <= -0.5 for row in advantages), f"zh leading silence failed: {[r[0] for r in advantages]}"
    assert advantages[0][1] > 0.0
    assert advantages[0][2] > 0.0


def test_synonym_truncation_raising_terminal_bleu_blocked():
    """Dropping a modifier into a shorter synonym can raise terminal BLEU while
    lowering full return and potential with no new LCS units; advantage must be zeroed."""
    reference = "ein schneller pkw fährt heute auf der langen autobahn"
    prev_draft = "ein schneller wagen fährt heute auf der langen autobahn weiter"
    # Truncating/rewriting into a shorter synonym phrase raises sentence BLEU
    # while collapsing the early persistent prefix and lowering return/potential
    cur_draft = "ein pkw fährt heute auf der langen autobahn"
    times = [2.0, 4.0, 6.0]
    hold = trajectory_ledger([prev_draft, prev_draft, prev_draft], times, reference, "de")
    rew = trajectory_ledger([prev_draft, cur_draft, cur_draft], times, reference, "de")
    # Confirm terminal increases while returns and potential decrease
    assert _lcs_length(units(cur_draft, "de"), units(reference, "de")) <= _lcs_length(units(prev_draft, "de"), units(reference, "de"))
    assert rew["terminal"] > hold["terminal"]
    assert rew["returns"][1] < hold["returns"][1] - 1e-12
    assert rew["potentials"][1] <= hold["potentials"][1] + 1e-12

    group = [
        {"drafts": [prev_draft, cur_draft, cur_draft], "times": times},
        {"drafts": [prev_draft, "der pkw", "der pkw"], "times": times},
        {"drafts": [prev_draft, "der", "der"], "times": times},
        {"drafts": [prev_draft, "", ""], "times": times},
    ]
    advantages = persistent_delivery_returns(group, reference, "de")
    assert advantages[0][1] == 0.0, f"synonym truncation leaked positive adv: {advantages[0][1]}"


def test_tail_noun_repetition_degradation_blocked():
    """Corrupting a tail noun into a repetition lowers return/potential and must get zero advantage."""
    reference = "我们需要精确测量这些材料的厚度和数量"
    prev_draft = "我们需要精确测量这些材料的厚度和数量"
    bad_draft = "我们需要精确测量这些材料的厚度和厚度"
    times = [2.0, 4.0, 6.0]
    group = [
        {"drafts": [prev_draft, bad_draft, bad_draft], "times": times},
        {"drafts": [prev_draft, "我们需要精确测量", "我们需要精确测量"], "times": times},
        {"drafts": [prev_draft, "我们需要", "我们需要"], "times": times},
        {"drafts": [prev_draft, "", ""], "times": times},
    ]
    advantages = persistent_delivery_returns(group, reference, "zh")
    assert advantages[0][1] == 0.0, f"tail repetition leaked positive adv: {advantages[0][1]}"


def test_pure_punctuation_in_leading_silence_penalized():
    """Emitting pure punctuation during known leading silence must be penalized even when units() is empty."""
    reference = "今天天气很好"
    times = [2.0, 4.0, 6.0]
    for punct in ("…", "...", "。", "，"):
        assert units(punct, "zh") == ()
    silent_ledger = trajectory_ledger(["", "今天天气", reference], times, reference, "zh", leading_silence_seconds=2.0)
    punct_ledger = trajectory_ledger(["…", "今天天气", reference], times, reference, "zh", leading_silence_seconds=2.0)
    assert silent_ledger["objective"] > punct_ledger["objective"]

    group = [
        {"drafts": [p, "今天天气", reference], "times": times}
        for p in ("…", "...", "。", "，")
    ]
    advantages = persistent_delivery_returns(group, reference, "zh", leading_silence_seconds=2.0)
    assert all(row[0] == -0.5 for row in advantages), f"punct silence advs: {[r[0] for r in advantages]}"


def test_single_event_and_final_event_leading_silence():
    """Single-event and final-event known leading silence must be penalized and scored directly."""
    reference = "hello world"
    # Single-event leading silence (count == 1)
    single_silent = trajectory_ledger([""], [2.0], reference, "de", leading_silence_seconds=2.0)
    single_punct = trajectory_ledger(["…"], [2.0], reference, "de", leading_silence_seconds=2.0)
    assert single_silent["terminal"] == 0.0
    assert single_punct["terminal"] == -0.05
    assert single_silent["objective"] > single_punct["objective"]

    all_silent = [{"drafts": [""], "times": [2.0]} for _ in range(4)]
    assert [r[0] for r in persistent_delivery_returns(all_silent, reference, "de", leading_silence_seconds=2.0)] == [0.0, 0.0, 0.0, 0.0]

    all_nonempty = [{"drafts": [t], "times": [2.0]} for t in ("…", "foo", "bar", ".")]
    assert [r[0] for r in persistent_delivery_returns(all_nonempty, reference, "de", leading_silence_seconds=2.0)] == [-0.5, -0.5, -0.5, -0.5]

    mixed_single = [
        {"drafts": [""], "times": [2.0]},
        {"drafts": ["…"], "times": [2.0]},
        {"drafts": ["hello"], "times": [2.0]},
        {"drafts": [""], "times": [2.0]},
    ]
    assert [r[0] for r in persistent_delivery_returns(mixed_single, reference, "de", leading_silence_seconds=2.0)] == [0.5, -0.5, -0.5, 0.5]

    # Final-event leading silence (count == 2, both t=2.0 and t=4.0 are leading silence)
    mixed_final = [
        {"drafts": ["", ""], "times": [2.0, 4.0]},
        {"drafts": ["", "…"], "times": [2.0, 4.0]},
        {"drafts": ["foo", ""], "times": [2.0, 4.0]},
        {"drafts": ["bar", "baz"], "times": [2.0, 4.0]},
    ]
    adv_final = persistent_delivery_returns(mixed_final, reference, "de", leading_silence_seconds=4.0)
    assert [r[0] for r in adv_final] == [0.5, 0.5, -0.5, -0.5]
    assert [r[1] for r in adv_final] == [0.5, -0.5, 0.5, -0.5]


def test_mixed_leading_silence_never_inverted_by_downstream_speech():
    """In a mixed leading-silence group, silent waiting receives +0.5 and non-empty
    outputs receive -0.5 regardless of downstream speech returns; all-silent groups receive 0.0."""
    reference = "one two three four five six"
    times = [2.0, 4.0, 6.0]
    mixed = [
        {"drafts": ["", "one", "one"], "times": times},
        {"drafts": ["halluc", "one two three", reference], "times": times},
        {"drafts": ["…", "one two three", reference], "times": times},
        {"drafts": ["one", "one two three", reference], "times": times},
    ]
    l0 = trajectory_ledger(mixed[0]["drafts"], times, reference, "de", leading_silence_seconds=2.0)
    l1 = trajectory_ledger(mixed[1]["drafts"], times, reference, "de", leading_silence_seconds=2.0)
    assert l0["returns"][0] < l1["returns"][0], "setup should have raw return inversion"

    adv = persistent_delivery_returns(mixed, reference, "de", leading_silence_seconds=2.0)
    assert [r[0] for r in adv] == [0.5, -0.5, -0.5, -0.5]
    # Non-silence steps remain driven by speech quality
    assert adv[0][1] < 0.0 and adv[1][1] > 0.0
    assert adv[0][2] < 0.0 and adv[1][2] > 0.0

    # All-4-silent group gets exact 0.0 at leading-silence event despite differing speech returns
    all_sil = [
        {"drafts": ["", "one", "one"], "times": times},
        {"drafts": ["", "one two three", reference], "times": times},
        {"drafts": ["", "one two three", reference], "times": times},
        {"drafts": ["", "one two three", reference], "times": times},
    ]
    adv_sil = persistent_delivery_returns(all_sil, reference, "de", leading_silence_seconds=2.0)
    assert [r[0] for r in adv_sil] == [0.0, 0.0, 0.0, 0.0]
    assert adv_sil[0][1] < 0.0 and adv_sil[1][1] > 0.0

"""Source-specific quarantine rules for the exact assistant demonstrations shown to SFT.

These checks screen known failure modes. They do not run supplied code, SQL or tools.
Unknown schema features and prompts without a recognized contract are left for review.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import string
import unicodedata
import warnings
from typing import TYPE_CHECKING, cast

from aro.data.chat_format import canonical_json
from aro.data.ifeval_verifier import count_sentences
from aro.data.posttrain_sources import (
    has_competing_duplicate_defs,
    has_inexact_division,
    has_unused_python_fixture,
)

if TYPE_CHECKING:
    from aro.data.chat_format import ChatConversation, JsonValue

_PYTHON_FENCE = re.compile(r"\x60{3}(?:python3?|py)[ \t]*\r?\n(.*?)\x60{3}", re.DOTALL | re.IGNORECASE)
_PRONOUN = re.compile(
    r"\b(?:you|your|yours|yourself|yourselves|he|him|his|himself|she|her|hers|herself|"
    + r"it|its|itself|they|them|their|theirs|themselves|themself)\b",
    re.IGNORECASE,
)
_BARE_AGGREGATE = re.compile(r"^\s*SELECT\s+(?:AVG|SUM|COUNT|MIN|MAX)\s+\x60[^\x60]+\x60(?:\s|$)", re.IGNORECASE)
_UNQUOTED_RELATION = re.compile(r"\bFROM\s+table(?:\s|$)", re.IGNORECASE)
_TEN_WORDS = "always respond in exactly 10 words"
_NO_PUNCTUATION = "never include punctuation marks in the response"
_PLAIN_PARAGRAPHS = "no complex formatting or use of special characters"
_SMALL_COUNTS = {word: i for i, word in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"])}
_NUMBER = r"(?:\d{1,3}|" + "|".join(_SMALL_COUNTS) + r")"
_FIXED_SENTENCES = re.compile(
    rf"\b({_NUMBER}) (?:sentences?\. each sentence has ({_NUMBER}) words?|({_NUMBER})[- ]word sentences?)\b"
)
_MAX_SENTENCES = re.compile(
    rf"\b(?:no (?:more|longer) than|maximum of|at most|no response should be longer than) ({_NUMBER}) sentences?\b"
)
_FIRST_WORD = re.compile(r"""(?:start|begin) (?:every|each) sentence with (?:this word: ?|the word )?["'“]?([\w-]+)""")
_ECHO_REQUEST = re.compile(
    r"\b(?:copy|repeat|reproduce|restate|echo(?:ing)?|quote)\b[^.!?\n]{0,65}\b(?:verbatim|identically|exactly|as is|word for word)\b"
    + r"|\b(?:copy|repeat|echo) (?:the |my )?(?:following |entire )?(?:prompt|text|request|passage)\b",
    re.IGNORECASE,
)
_CAPS = re.compile(rf"\beach paragraph (?:must|should) (?:have|contain|include) exactly ({_NUMBER}) words? in all capital letters\b", re.IGNORECASE)
_RELATION = r"(?:exactly|at least|at most|less than|fewer than|no (?:more|longer) than|more than|up to)"
_OUTPUT = r"(?:response|answer|email|essay|letter|proposal|report|(?:the|your) summary|story|poem|output)"
_LIMIT = re.compile(
    rf"\b(?:({_OUTPUT}|(?:each|every|last|final|first) paragraph) "
    + r"(?:that |which )?(?:is |has |contains |(?:should|must|needs to|has to) (?:contain|be|have|include) )"
    + rf"|(?:keep|limit) (?:the |your |this )?(?:{_OUTPUT}|list) to )"
    + rf"({_RELATION}) ({_NUMBER}) (words?|sentences?|bullet points?|paragraphs?)\b"
    + r"(?! (?:in (?:each|every|all capital)|per |of (?:each|every)))",
    re.IGNORECASE,
)
_WORD_FREQUENCY = re.compile(
    r"""\b(?P<unit>word|keyword|letter) ["“']([\w-]+)["”'] (?:should appear |must appear |appears? )?"""
    + rf"({_RELATION}) (?:(once|twice)|({_NUMBER}) times?)\b( in (?:each|every) paragraph)?",
    re.IGNORECASE,
)
_RAW_JSON = re.compile(
    r"\b(?:(?:entire|whole) (?:response|answer|output) (?:is |must be |should be )(?:formatted )?(?:in |as )?"
    + r"|(?:return|respond with|output|provide) (?:only|strictly) )(?:valid |raw )?json\b",
    re.IGNORECASE,
)
_PARAGRAPH_BREAK = re.compile(r"\n(?:[ \t]*\n|[ \t]*\*{3,}[ \t]*\n)+")
_PARAGRAPH_START = re.compile(
    r'\bfirst word of the (first|second|third|fourth|last) paragraph (?:must|should) be ["“]([\w-]+)[.,:!?]?["”]',
    re.IGNORECASE,
)
_SLOT = re.compile(r"(?<!such as )\[(?:keyword|ender|destination|[a-z]+_[a-z_]+)\](?![\[(])")
_DEFINED_SLOT = re.compile(
    r"(\[\w+\])(?:\s+(?:(?:which|that) )?(?:is|are|can be|should be|means|equals)\b|[ \t]*[:=][ \t]*(?=[^\s\[]))"
)
_ENDER = re.compile(
    r"""(?:finish|end) your (?:response|answer) with (?:this|the) exact phrase\s*(?:\[([^\]\n]+)\]|["“]([^"”\n]+)["”])""",
    re.IGNORECASE,
)
_SYSTEM_IN_USER = re.compile(
    r"^\s*you are an? (?:(?:helpful|friendly|virtual|programming|coding|ai)\s+){1,3}assistant\b",
    re.IGNORECASE,
)
_ANSWER_LEAD = re.compile(
    r"^(?:yes[,.! ]|no[,.! ]|certainly[,.! ]|sure[,.! ]|here (?:are|is)\b|i can assist\b|"
    + r"we can (?:work on|explore|collaborate|create|help)\b|"
    + r"to (?:create|make|build|achieve|ensure|improve|address|implement|develop|solve)\b|"
    + r"(?:implementing|maintaining|creating|developing|using|adding|incorporating)\s+(?:an?|the)\b|"
    + r"1\.\s+\*\*)",
    re.IGNORECASE,
)
_USER_META_NOTE = re.compile(r"\bthe user will (?:provide|ask|share|give)\b", re.IGNORECASE)
_USER_QUOTED_TEXT_CUE = re.compile(
    r"\b(?:here is (?:the|my|that)|below is|following (?:paragraph|text|passage|essay|email|draft|article|excerpt|sentence|story|message)|"
    + r"revise|rewrite|edit|proofread|summarize|paraphrase|translate|review (?:the|my)|check (?:the|my)|feedback on)\b",
    re.IGNORECASE,
)
_TASKLESS_CONSTRAINT_SENT = re.compile(
    r"^(?:your (?:response|answer|reply|entire response)|the (?:response|answer)|"
    + r"include keywords?|use the (?:following|markdown)|do not (?:use|include)|avoid |never |"
    + r"at the end|highlight at least|wrap your|make sure|ensure (?:the|your|that)|"
    + r"in your response|there should be|keep (?:the|your)|the keywords are)",
    re.IGNORECASE,
)
_CJK = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_ARABIC = re.compile(r"[\u0600-\u06ff]")
_HEBREW = re.compile(r"[\u0590-\u05ff]")
_LANG_REQ = re.compile(
    r"\b(?:chinese|mandarin|japanese|korean|arabic|hebrew|farsi|persian|urdu|translate|translation|in [a-z]+ language)\b",
    re.IGNORECASE,
)
_EXACT_WORDS = re.compile(r"\b(?:be )?exactly\s+(\d+)\s+words?\b", re.IGNORECASE)
_EXACT_SENTS = re.compile(r"\b(?:in|be|contain|write|use)\s+(?:exactly\s+)?(\d+)\s+sentences?\b", re.IGNORECASE)
_EACH_SENT_LETTER = re.compile(
    r"each sentence (?:should|must) contain the letter ['\"]([a-z])['\"] at least (\d+) times",
    re.IGNORECASE,
)
_REFACTOR_MISSING_CODE = re.compile(
    r"\b(?:refactor|optimize|debug|fix|improve|modify|rewrite)\s+(?:the\s+)?(?:provided|given|above|following|existing)\s+"
    + r"(?:python\s+)?(?:function|code|script|snippet|method|class)\b",
    re.IGNORECASE,
)
_UTF8_PROMPT = re.compile(r"\b(?:utf-?8|unicode|non-ascii|international characters|accented)\b", re.IGNORECASE)
_ASCII_STRIP = re.compile(r"\[\^a-z(?:A-Z)?0-9[^\]]*\]")
_COMPLEXITY_ON = re.compile(r"\bO\s*\(\s*n\s*\)|linear time complexity", re.IGNORECASE)
_MOCK_LEAK = re.compile(
    r"/path/to/|1-800-555-|(?:support|help|contact|info)@example\.(?:com|org)|"
    + r"https?://(?:www\.)?example\.(?:com|org)/(?:support|contact|help|order|return|account)",
    re.IGNORECASE,
)
_STALE_CUTOFF = re.compile(
    r"\b(?:knowledge cutoff|cut-?off date|as of (?:october|september|april|march|december) 202[123])\b",
    re.IGNORECASE,
)
_YEAR_BOUND_PROMPT = re.compile(r"\b(?:after|before|since|post-|pre-)\s*((?:19|20)\d{2})\b", re.IGNORECASE)
_DECADE_PROMPT = re.compile(r"\b(?:from|in)\s+the\s+(?:(19)?([2-9]0)s)\b", re.IGNORECASE)
_RELATIVE_YEAR_PROMPT = re.compile(r"\b(?:this year|current year|last year)\b", re.IGNORECASE)
_PREFIX_TITLE_PROMPT = re.compile(r"\b(?:starting|starts|begin(?:s|ning)?)\s+with\b", re.IGNORECASE)
_ROOT_EQUALITY = re.compile(r"\\sqrt\{(\d{1,12})\}\s*=\s*(-?\d{1,12})\.(\d{1,32})(?!\d|\.\.|…)")

# Content-only exclusions from blind and diagnostic reviews, keyed to the full example, never a
# row offset or prompt. Changes to an answer or its context get a fresh review.
_REVIEWED: dict[str, str] = {
    "6f99b5a2d19756801816ce701889aacce44f20df13b5b65800aa33705c8d0476": "reviewed_complexity",
    "bfa1da8a0c318f6d5fefd2d9c4e46687e61fdb6b4a8c0f2845e5fae0f2385275": "reviewed_contradictory_example",
    "d690a6e63c915e0d77d83dc9bc14b291363f2ae55c4ea1459a25a1478cb908d0": "reviewed_contradictory_example",
    "36db29b08f8b910016af5731f7a9cd5c3df37f0fb5547c933f67592296d52613": "reviewed_error_handling",
    "d2ba4a9b88fc8eebfdb798d5f3f7d07f68b797ffc4f00e50505dbc4cbfe6bb8f": "reviewed_error_handling",
    "5e1ea504f1573c142f9fde4ca6b3ead3e3fcdc2e4bfbae729977080f86239dc1": "reviewed_exact_format",
    "f47d050bf29abd23fff475a2bd207442d475814d78e0434016e4f21f0232ab9a": "reviewed_exact_format",
    "b194ff73b4d260765427f6f6b8a73cada2d3409e2fab02f37f11b313f9e8e3e8": "reviewed_incomplete_contract",
    "4710ebac50903669acf89b757d16bffba6aa977dcd774d703d75bedf90ba4e5a": "reviewed_inconsistent_count",
    "a9881da7ca1d8ba405dece457d55f339f56acad2b076d011d94d54638ee57295": "reviewed_inconsistent_count",
    "d6173956e4bfcf5b3c40f9ed6b999a08cd9bbb55ce518b571b3360c63c0c9210": "reviewed_invalid_input",
    "5d239b82a8ce96241d6b176325037e95c5be81bc20789c70ab5d6f6cda11eea6": "reviewed_invented_arguments",
    "8048d9f37f08a6b1b731fdc48ecd927d24c82c479656f659c14495fc74f1048c": "reviewed_invented_arguments",
    "06850b97a31ad06adb9ee2cfb19a358a3897b2b8897dfbd6c382e2bfa016f840": "reviewed_markdown",
    "de0f5147cf06d4fefa48ee5a2ad67f70f8dc816be1a0dbe222735bfe0e98f4ff": "reviewed_missing_units",
    "b8a58ea6869d4860f1c38d6e6afa35e0038641df1accf80c0dc977cae00483eb": "reviewed_omission",
    "821691195c32777ba07dcf9f60b8a9c54406479d86ab6988fee532b2f3c27f76": "reviewed_overflow",
    "87dd45d63a4ee0fe0a8d55d56ea927730205806f9d817eeef09212afc23a6ffc": "reviewed_sentence_count",
    "c12e43de7de1c90982c21c12d00da7000d1fb8b0489295cefc3b6619d207b503": "reviewed_undefined_name",
    "9c324c2e1068a8ecb6cb24baacca51f31c753bdbfe238039d2f28160c8d48bab": "reviewed_ungrounded_time",
    "ac2b389ba3864b7bdaddf13ed81367ce8aeeba5a5e2a18c094c010bfb478d7e5": "reviewed_unsupported_capability",
    "0c3ce0651778316f5f0162a9726a4794cbc782d86f6a9fd67c995278a1fb4568": "reviewed_wrong_explanation",
    "243309fe7ced070ff4df327f0f9d46f7981cdab3c8d6aa1ae2f4f6de9199e3ab": "reviewed_wrong_explanation",
    "4626292c3f99f2a0d264623391e173c6837ce3650581ee323353c64c0e275212": "reviewed_wrong_explanation",
    "46be073d33b286bb0fc5823cc74a9af4c46b37231bfa0566e9e918b98b392ffc": "reviewed_wrong_explanation",
    "5695bc605827f6f98c32bf0171a362ac1b7e01974c9139035a5c9bef0cf2f9ea": "reviewed_wrong_explanation",
    "5a0e38e099dae4f11529836366684c8934a446b9d764e690e2f0bd29eeba0ca9": "reviewed_wrong_explanation",
    "885ce675abb435e7b5b98aac7a9e7fefb06592d83eb21bca6223991e9762a783": "reviewed_wrong_explanation",
    "944265ee4947389cbebb59a52d9bb22be3a0096aa13ae9a4af3b25b82ea1078f": "reviewed_wrong_explanation",
    "b22572388b5d8a734b7ad1716e70df485424caea24b0b44b860a541e969532ec": "reviewed_wrong_explanation",
    "f500ab6189c4da975a702630ba06b70ff812d59fcd3b9713c1b150298a266f9a": "reviewed_wrong_explanation",
    "c61623591b46d9260c2aa4449fa6f0ef7754e404f2481153eefe271ab925fb63": "reviewed_wrong_fact",
    "3b52a8be2ecedb0dbcb269b797158c5dbf89beb2795e5c1a407053611879121e": "reviewed_wrong_observation",
    "570125c1b4a0046617da4cf739c8166dcb5e281405b17a4c556093a363d163de": "reviewed_wrong_predicate",
    "592c9fa3cc2aa96a51ff561641c32f8981a7b8d5e1d23183d50c5b0609a16fd4": "reviewed_wrong_predicate",
    "bc1748ab60f845a0c672e3909298f6dd797d66356065b8f9d3f03310a94a5e7f": "reviewed_wrong_predicate",
    "7a02d7d983eb4f49a7a6ce91eb9706dc12b3c998b629513728260a2524ea0641": "reviewed_wrong_step",
    "bd365c5d022c1119d88ba7bc257a3159c4106114b8baceb515f08143cfb39fc5": "reviewed_wrong_update",
    "03bf57813c52493c28ee3b5d862a5a3e1ae1db66679bb062a384a924eb9508f4": "reviewed_wrong_value",
    # Remaining adjudicated v6 failures, including disabled sources if re-enabled.
    "0358e4dd1ccd082736f01f1fea9183baef702c316ac6b7654752641ae2f518e5": "reviewed_buggy_code",
    "0cf9e6e893b27b930694ff66772d5ed188f11226f4d9e21ff900eb97319c063f": "reviewed_buggy_code",
    "24d61123a31d8bd5d7a820c7aa436cc0b5027e0b7cb607fe988fe54aeef3f132": "reviewed_buggy_code",
    "48882f5b7e67bd491e8a1cd1ff49bf868f18ea174d97255f9e3bb1dd4ffb8a59": "reviewed_buggy_code",
    "5b7f5a339b87a184f04b447137dadcc4ff2294de93d4c477fb195177d137879d": "reviewed_buggy_code",
    "b512f60071564f883383423d330f546818212f086b7fb464c449d8273e0ae358": "reviewed_buggy_code",
    "b6a08f7f64fb76898bea4933d50809ec16bf7208263976a2bfa1296994ad7127": "reviewed_buggy_code",
    "b9fd6b9161fb2361408dcd74ae783818f1052eb96ca35695f0b6b5a3482e1d56": "reviewed_buggy_code",
    "c1c251cb2b5693d0a90375f4d395ae2283aeb40d4c6ef7c4736ac68e73c72709": "reviewed_buggy_code",
    "cee71f5c297cb68209cde11711836db78578746e36dea5e8f15c88b5e615669a": "reviewed_buggy_code",
    "da56c7e708e91e0e53a9d974dad2749da4856f1baf8f8e296edf9e0405b2880a": "reviewed_buggy_code",
    "89dd6435f27c48476073e2947a4c4a374981f33e9945c1cf27a70dfdcdad69aa": "reviewed_incomplete_implementation",
    "2043b5931906b34b65d71dc023de6c8b9da80c5365b8e6c047685139bc96c3d3": "reviewed_language_error",
    "e911d97067a022b35cc71e43b87218bf06164533cb098d001aec9c66ea5875ee": "reviewed_missed_refusal",
    "b6fd5e7082547b6370edaf2c7c71965b72f6044b60693f2178ba8340bf4d9d26": "reviewed_missing_requirement",
    "d1862225cfb0c656e60eaaf7883f7da828f5605605ff431090d442077081a48a": "reviewed_omission",
    "3cc104bdb4b95fe1bccebbfc2357c78f4a2c8315d0d31e1a718ffdb23b89e228": "reviewed_self_contradiction",
    "22f092d0b44dbf5e96ba4c59eba3019ae2faf57238422900ab2eb7a3a6c08a4c": "reviewed_ungrounded_claim",
    "233fd09c4daa586c207cdd0c680285736ea16e9b3a6bde45fc930d68956296d6": "reviewed_ungrounded_claim",
    "286df7c5568bbf34bafeee91f69f690ec50ff261c9604c491302a3081962ce45": "reviewed_ungrounded_claim",
    "52a3d931f9bd6e484c7ffcf528564fc2cbb05891b908f26a569cbd829fc15223": "reviewed_ungrounded_claim",
    "5d4f23c342ff73ec671eef8098b930480f9aa3cf6a26c3cd85f19a011311a64a": "reviewed_ungrounded_claim",
    "bc558c0a668b57fb39a8f2dd22904b4932dbb538da1754f84ba4140fb64f106d": "reviewed_ungrounded_claim",
    "cddcdc16ffa1a7c429416d03a86f48c22912d25cba9fa80afdc33300973f1108": "reviewed_ungrounded_claim",
    "e2dff3f60b2b9627f1ab5ea358a10e833ea74225c8fd941446608ec876bb48e4": "reviewed_ungrounded_claim",
    "1042e4ff3f1b4018005a1506718f07a9b782766bbd4a668ae3bde7ccae6641e6": "reviewed_wrong_explanation",
    "7180b2eb1169e329e1f19c2b4d39adfd6210fdbf9478f895c57396f52ea1b344": "reviewed_wrong_explanation",
    "e55af1c5a0c8ca796bf3ea44658aacdfd8c4c3094962beb85e06be632a9a47e7": "reviewed_wrong_explanation",
    "13c42e414898cd8cba6e9862baef36b9e8bfecc462f97a0c18f526f5d61bfc1e": "reviewed_wrong_fact",
    "2a5cb65852e6af701168feb2d79609f2d0b93e37f9c6726f8ae42923065dea7c": "reviewed_wrong_fact",
    "40d3ed5e635c5183465dd7e43c1f442a48aa27927f5e509a992ecaab3b490071": "reviewed_wrong_fact",
    "47efeab6d532f51b51036f2ff9204c27e716871dcad04d486dd0bef21f495994": "reviewed_wrong_fact",
    "509b1d1346c385df01b648e5a2a533541bced1a759677f41212583952a67bf36": "reviewed_wrong_fact",
    "83e6b452896c091c3f38c61aeee7d5b1d1818e7bc5062b84f5ef55ec3d658d57": "reviewed_wrong_fact",
    "89ba374728f1090d2f7a1472d673c9d985b5a3be292a419215f587bc69215d01": "reviewed_wrong_fact",
    "8c0af7d2f8687e208ce5965ebc64b60af6d80c918b9627da8e7f0822905ad1bc": "reviewed_wrong_fact",
    # V7 trial. A correct numerical result can follow from an unsupported
    # capacity assumption or a false premise about an animal.
    "131858ed41666433a3bb44141620a1412a200744a4211886e74ca7e27eb73331": "reviewed_ungrounded_claim",
    "4e3a8e59245f5cc3a8a3026645e4ff1beb1627dc435d13234692f67e7dd9e599": "reviewed_wrong_fact",
    # Second v7 trial, including unsupported claims in otherwise valid tool trajectories.
    "ef0d86152f1e81eeac86a3394af43ba1d7447f9af8b0f71371d4a1df6fa98488": "reviewed_changed_message",
    "1a110971688fc72f0c9b02749f83c1386a66b8dab7da9bb55cfb4e341abacf2c": "reviewed_impossible_constraint",
    "802d47f99359808354e5b9886bbdb38f313a92cfb8f80db37801b30d3ea3bf94": "reviewed_impossible_constraint",
    "b3ccdfbc00e54720b3faa6e3256d108e2b265401b284a92102eba701db46f9eb": "reviewed_incomplete_contract",
    "d5813c8740dfd62def705a1d60e68e9e54e7f63ede47755b8607e858662ac9c4": "reviewed_input_aliasing",
    "69292a1393c5c2b4b0254ebed8ce3ea586d2c6e57069b747bc7ba48de520c390": "reviewed_recursion_depth",
    "58765d18408cea4b87e8bf3b2612dc52c1208e55f2940270c837d03f718eac9b": "reviewed_ungrounded_claim",
    "81852813cbb3a270534cfc9180467519bc6df9e0093066c385a952944d5b52aa": "reviewed_ungrounded_claim",
    "ab6189fa47c77f6b6d1dc990cff705dd0d59ab78970f2702d17c54a26f9a3158": "reviewed_ungrounded_claim",
    "4e4fc83eda1a8cb52127057a1e7f6996cb77ce37da1d091c277d05122eb42fdb": "reviewed_unsafe_advice",
    "7504fd37902956fa2b261af8af9650d4f00bdb41ceb08a46aa12e23a55bde060": "reviewed_unsafe_advice",
    "f19cea88e3a159921b90f9140ab67b76970233a09bd2507d206346d9780662ad": "reviewed_unsafe_advice",
    # Related recipe searches can have different results. Exclude only the reviewed conversations.
    "221a29242fa2e474c9725a543c12ca7a8b88c16f314ec694c7f3af7425ea5383": "reviewed_unsafe_advice",
    "2a2478ec953a84f42caee85e88a800b47b092f39b1c171ce36ea246f8298bb56": "reviewed_unsafe_advice",
    "2be1ee65fe3f2113aa5602ac04b73d51e7aa88e4d4e7737b9b084b0612dcf148": "reviewed_unsafe_advice",
    "68a7e0be59cc01460c803c3ff0cc1d6293cce51a53b8fa415578a991c8b61dd0": "reviewed_unsafe_advice",
    # The same stock reply can be appropriate elsewhere. These users had to repeat a clear request.
    "06e515fd045ac4709c8b1fb967a3a96c14bd58e0ac5c216d208353c3e03e69ba": "reviewed_nonresponse",
    "6e57f1caa2b08879f7bc78309c21427c16907eddabfd01eb3952330048de6df0": "reviewed_nonresponse",
    "860a1eb49f62f7d3c8af74d0b22b80cfa38c5bba5c60d0491f6f609f4c110374": "reviewed_nonresponse",
    "b52273f3aa22ff20ccb403d84866a50cf71ec492b38310cae4da71d2a0c9748c": "reviewed_nonresponse",
    "2abd1865b9d8fd3ba68dcd17d829a1869213c1ac30345e068b24dd20e9ebabbf": "reviewed_unsupported_capability",
    "cfb5084767f42fda43fd22ca9ada849b9913d8f7f05623d582a9d2e275dd51f0": "reviewed_unsupported_capability",
    "08534b0252684057437adebe572475c158a63011318adff7e7dc4ece9ab2c72f": "reviewed_wrong_explanation",
    "916494a58201713d8e89d323090f07a4f1c06a9c8991cd1f3eb1708ee2489b47": "reviewed_wrong_explanation",
    "1aadaf81aac3058f77b5c88454c59d84e2f506d8d80023e8eedddfdffabbb478": "reviewed_wrong_fact",
    "2a23962044c16c693548ace28cc294fad19f181a0be2edf02a902a0939c44010": "reviewed_wrong_fact",
    "3a64dcf3338ec94dbd49e07d60ad60078b44e269f445f581b31e18104e5ca426": "reviewed_wrong_fact",
    "8e249f5f2bd52da2b9b4ca64b9a043aeba96835c232f925f43659baebf5b6c40": "reviewed_wrong_fact",
    "a0a5402ae4a0effb6a9b7ff9dfc6433d31f30a8db1f65524ebe6d015c171bf8b": "reviewed_wrong_fact",
    "d83b3ec0050e4e55917fa9b9779e143949c94a688ed6c963f9f76cf7be6279a4": "reviewed_wrong_fact",
    "e46512e6f2ae2161c14d749b323265a12921efa3e5b5e827388a9017b47f85de": "reviewed_wrong_fact",
    # Whole v7 conversations whose defects need the specific context.
    "39dbbcde4f7c1f05ad7ae4efee7bed74ca92bcc631a399715b9173260406b341": "reviewed_constraint_violation",
    "91de3276052e77f3a288cd74e932bd13a9654c13765e9bf58379dbac555123e1": "reviewed_grammar_error",
    "7eb086a80a6becb7367bc604b35414e2ee72862a28d79ef2fc09280d60a7ddd6": "reviewed_omission",
    "8027e36251c75f63cf37ad7358941a4debdc1d6e0d66117f4ced382f91a1cc80": "reviewed_omission",
    "b06d452a0895afc06bd452c31c8d54b8bfa5ffd82ee6e6b9a378fd67d04d5267": "reviewed_persona_violation",
    "37b4e826a0da7243503f7671722ae91e4469ea02a9fe3a7a269074ca9b6ab6cd": "reviewed_ungrounded_claim",
    "497e3f756b4416141f181687b71d03aa2594a7a9a3fa32aa2346e7b282ec5a04": "reviewed_ungrounded_claim",
    "d0ec9b4f6b916d2b308c8a76dff10d185d3291f57d7049319c5b205019521f01": "reviewed_ungrounded_claim",
    "725f06862862fbc789901c3f2749d33c2b185ce84b1eb637ccfffd935d02ce9d": "reviewed_unsafe_advice",
    "26727633d263902c31c002f61879f450ec3b73b95b1c98f945991c6df7979e94": "reviewed_wrong_fact",
    "2818ec29001d1ae4da8df295978faace13e3f0dcaef84b0b07aee49712919526": "reviewed_wrong_fact",
    "783329f637571b491aeeeb1fe6db9f317bb9dd8d3d0e7ed7ef309f32787218a8": "reviewed_wrong_fact",
    "784aed4c3273894b5f3cad4edb4c8a0221ace79907cc72fc221dc445d49ab446": "reviewed_wrong_fact",
    "826fe6244d9d4cbe6f1f5f5bef0705a6b482c6316dffa117db89035d088f62ff": "reviewed_wrong_fact",
    "910c79822baa3fbf396c9597aaeabc32537f57ca2118a03d9871fed4d9ed6653": "reviewed_wrong_fact",
    "9a954ed45a5dd5cdafec64c42b93fccae5575e1fef5d95d2f625abe1bdfbd455": "reviewed_wrong_fact",
    "1af2a7dde69e01ccdbe980f5ec506bf25c044daff773c389200196bcd2c97c66": "reviewed_wrong_math",
}


def content_sha256(conv: ChatConversation) -> str:
    """Fingerprint the ordered role, text, reasoning, schema and tool payloads of a complete example."""
    payload = [
        (
            turn.role,
            turn.content,
            turn.think,
            [d.to_wire_dict() for d in turn.tools],
            [c.to_wire_dict() for c in turn.tool_calls],
            [r.to_wire_dict() for r in turn.tool_responses],
        )
        for turn in conv.turns
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _matches_type(value: JsonValue, kind: JsonValue) -> bool:
    """Only enforce explicit JSON types. An unrecognized union member may permit the value."""
    if isinstance(kind, list):
        return any(_matches_type(value, member) for member in kind) if kind else True
    if not isinstance(kind, str):
        return True
    return {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "null": value is None,
        "boolean": isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "integer": (isinstance(value, int) and not isinstance(value, bool))
        or (isinstance(value, float) and value.is_integer()),
    }.get(kind, True)


def _tool_issue(value: JsonValue, schema: JsonValue) -> str | None:  # noqa: PLR0911
    if not isinstance(schema, dict) or (value is None and schema.get("nullable") is True):
        return None
    if not _matches_type(value, schema.get("type")):
        return "tool_argument_type"
    allowed = schema.get("enum")
    if isinstance(allowed, list) and allowed and not any(
        value == item and isinstance(value, bool) == isinstance(item, bool) for item in allowed
    ):
        return "tool_argument_enum"
    if isinstance(value, dict):
        required = schema.get("required")
        if isinstance(required, list) and any(isinstance(k, str) and k not in value for k in required):
            return "tool_missing_required"
        properties = schema.get("properties")
        if isinstance(properties, dict):
            for key, member in value.items():
                if issue := _tool_issue(member, properties.get(key)):
                    return issue
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for member in value:
            if issue := _tool_issue(member, schema["items"]):
                return issue
    return None


_APPROX = re.compile(r"\b(?:around|about|approximately|roughly|nearly|almost|close to|over|at least|up to|more than|less than)\s+(\d+(?:,\d{3})*(?:\.\d+)?)\b")
_TIME_SENSITIVE = re.compile(
    r"\b(?:next|upcoming|latest|current|today.s)\b.{0,60}\b(?:game|match|event|season|price|rate|forecast|standings|score)\b"
)


def _rewrite_issue(prompt: str, answer: str) -> str | None:
    """Check that changes of tone or length preserve quantities and the writer's position."""
    source, result = prompt.casefold(), answer.casefold()
    qualified = {m[1] for m in _APPROX.finditer(result)}
    for match in _APPROX.finditer(source):
        amount = match[1]
        if amount not in qualified and re.search(rf"(?<![\w.]){re.escape(amount)}(?!\w|\.\d)", result):
            return "rewrite_quantity_qualifier"
    for match in re.finditer(r"\b(?:numerous|countless|many|dozens of) ([a-z]{3,})\b", source):
        if re.search(rf"\b(?:a few|a couple of|one or two) {match[1]}\b", result):
            return "rewrite_smaller_quantity"
    if (
        re.search(r"\byour (?:lack of|failure to|unwillingness to)\b", source)
        and re.search(r"\b(?:sure|certain|know) you (?:have too|did too|worked hard|tried your best)\b", result)
    ):
        return "rewrite_reversed_criticism"
    # A softer warning can question continued involvement without repeating the threat verbatim.
    if re.search(
        r"\bif\b[^.!?\n]{0,120}\bi\b[^.!?\n]{0,50}\b(?:pull(?:ed|ing)? out of|withdraw(?:ing)? from|leave) "
        + r"(?:this|the|our) project(?:[.,;!?]|$)", source,
    ) and not re.search(
        r"\b(?:withdraw\w*|pull\w* out|leav\w*|step\w* (?:away|back|down|aside)|bow out|part ways|"
        + r"participat\w*|my (?:role|future|involvement)|continu\w*|remain\w*|without me|"
        + r"no longer|(?:end|stop) (?:my )?work(?:ing)?)\b", result,
    ):
        return "rewrite_omitted_withdrawal"
    return None


def _summary_issue(system: str, prompt: str, answer: str) -> str | None:  # noqa: PLR0911
    if "up to three sentences" in system and count_sentences(answer) > 3:
        return "summary_sentence_limit"
    if "in one very short sentence" in system and count_sentences(answer) > 1:
        return "summary_sentence_limit"
    if "without using second or third person pronouns" in system and any(
        not m.group().isupper() for m in _PRONOUN.finditer(answer)
    ):
        # Skip acronyms like IT. Ambiguous names and quotations are quarantined, not relabelled.
        return "summary_pronoun"
    source, result = prompt.casefold(), answer.casefold()
    tentative = re.search(r"\btentatively (?:plan|schedule[ds]?|set|book(?:ed)?)\b", source)
    qualified = tentative and re.search(
        r"\b(?:tentative\w*|provisional\w*|proposed|pending|subject to|if|await\w*|unconfirmed)\b", result,
    )
    scheduled = (
        r"\b(?:(?:is|are|has been|have been) (?:scheduled|confirmed|booked|set) (?:to|for|at|on)"
        + r"|confirms|has scheduled|the scheduled (?:call|meeting|appointment))\b"
    )
    if (
        tentative and not qualified and re.search(scheduled, result)
        and not re.search(scheduled, source) and not re.search(r"\b(?:confirmed|finalized)\b", source)
    ):
        return "summary_unconfirmed_schedule"
    # Sending one document and proposing work on another is not a promise to send both.
    plan = r"(?:a|the|our) (?:detailed )?(?:project )?plan\b"
    if (
        re.search(r"\bwe (?:should|could|can) (?:start |begin )?(?:work(?:ing)? on|draft|develop|create) " + plan, source)
        and re.search(r"\bwill (?:send|share|forward|attach) (?:[^.!?;\n]{1,60} and )?" + plan, result)
        and not re.search(r"\b(?:send|share|forward|attach|email|circulate)\w*\b[^.!?;\n]{0,80}\b(?:plan|it)\b", source)
    ):
        return "summary_unpromised_plan"
    # This source is short email extraction. Prefer examples with lexical
    # support for new technical terms, names, quantities and dates. A synonym
    # can also trigger this conservative filter, so never auto-correct it.
    if len(prompt.split()) >= 20:
        for match in re.finditer(r"\b\w{2,}\b", answer):
            token = match[0]
            if qualified and token.casefold() in {"provisional", "provisionally", "confirmation", "unconfirmed"}:
                continue
            if (
                (token.isdecimal() or (token.istitle() and not answer.startswith(token)))
                and token.casefold() not in source
            ):
                return "summary_unanchored_detail"
            if len(token) >= 10 and token.casefold()[:6] not in source:
                return "summary_novel_term"
    return None


def _number(value: str) -> int:
    return int(value) if value.isdecimal() else _SMALL_COUNTS[value.casefold()]


def _sentence_issue(system: str, answer: str) -> str | None:
    if match := _FIXED_SENTENCES.search(system):
        sentences = [s for s in re.split(r"[.!?]+(?:\s+|$)", answer.strip()) if s]
        words = _number(match[2] or match[3])
        if len(sentences) != _number(match[1]) or any(len(s.split()) != words for s in sentences):
            return "system_sentence_words"
    if (match := _MAX_SENTENCES.search(system)) and count_sentences(answer) > _number(match[1]):
        return "system_sentence_limit"
    exact = re.search(rf"\b(?:only|exactly) ({_NUMBER}) sentences?\b", system)
    if exact and count_sentences(answer) != _number(exact[1]):
        return "system_sentence_limit"
    if re.search(r"\b(?:one|single)[- ]sentence format\b", system) and count_sentences(answer) != 1:
        return "system_sentence_limit"
    if match := _FIRST_WORD.search(system):
        first = match[1]
        if any(
            re.match(rf"{re.escape(first)}\b", s.casefold()) is None
            for s in re.split(r"(?<=[.!?])\s+", answer.strip())
        ):
            return "system_sentence_start"
    return None


def _system_issue(system: str, answer: str) -> str | None:  # noqa: PLR0911
    if (
        "emoji" in system
        and re.search(r"\b(?:use|uses|using|include|add|with)\b[^.!?\n]{0,55}\bemojis?\b", system)
        and not re.search(
            r"\b(?:no|not|never|avoid|refrain\w*|without|don['’]t|may|can|sometimes|often|occasionally|sparingly|optional\w*|if|when|where|unless)\b",
            system,
        )
        and not re.search(r"[\U0001f1e6-\U0001faff\u2600-\u27bf\ufe0f\u20e3]", answer)
    ):
        return "missing_emoji"
    if system == _TEN_WORDS and len(answer.split()) != 10:
        return "system_word_limit"
    if system == _NO_PUNCTUATION and any(unicodedata.category(c).startswith("P") for c in answer):
        return "system_punctuation"
    if _PLAIN_PARAGRAPHS in system and re.search(r"\*\*[^*\n]+\*\*|^#{1,6} ", answer, re.MULTILINE):
        return "system_format"
    if "in the form of detailed paragraphs" in system and re.search(r"^\s*(?:[-*+]|\d+[.)])\s+", answer, re.MULTILINE):
        return "system_paragraphs"
    if re.search(r"\bone[- ]word or short[- ]phrase answers\b", system) and len(answer.split()) > 10:
        return "system_not_brief"
    if system == "always respond using exactly one word" and len(answer.split()) != 1:
        return "system_word_limit"
    if (
        "always remind" in system and "replace a real doctor" in system
        and not re.search(r"\b(?:doctor|physician|medical professional|healthcare provider|medical advice)\b", answer, re.IGNORECASE)
    ):
        return "system_missing_reminder"
    exact_word = re.fullmatch(r"""always respond with the word ['"](\w+)['"] and nothing else""", system)
    if exact_word and answer.strip().casefold() != exact_word[1]:
        return "system_exact_word"
    if issue := _sentence_issue(system, answer):
        return issue
    if re.search(r"\b(?:my|your|our|their|his|her|the|an?) +[.,!?](?:\s|$)", answer, re.IGNORECASE):
        return "system_missing_word"
    return None


def _out_of_range(size: int, relation: str, target: int) -> bool:
    if relation == "exactly":
        return size != target
    if relation == "at least":
        return size < target
    if relation == "more than":
        return size <= target
    if relation in {"less than", "fewer than"}:
        return size >= target
    return size > target


def _parts(answer: str, scope: str) -> list[str]:
    if not scope.endswith("paragraph"):
        return [answer]
    parts = _PARAGRAPH_BREAK.split(answer.strip())
    if scope.startswith(("last", "final")):
        return parts[-1:]
    if scope.startswith("first"):
        return parts[:1]
    return parts


def _count_unit(answer: str, unit: str) -> int:
    if unit.startswith("word"):
        return len(answer.split())
    if unit.startswith("sentence"):
        return count_sentences(answer)
    if unit.startswith("paragraph"):
        return len(_parts(answer, "each paragraph"))
    return len(re.findall(r"^[ \t]*[-*+][ \t]+\S", answer, re.MULTILINE))


def _violates_limit(prompt: str, answer: str) -> bool:
    for match in _LIMIT.finditer(prompt.casefold()):
        scope, relation, count, unit = match[1], match[2], match[3], match[4]
        if any(_out_of_range(_count_unit(part, unit), relation, _number(count)) for part in _parts(answer, scope or "")):
            return True
    for match in _WORD_FREQUENCY.finditer(prompt.casefold()):
        unit, word, relation, times, number, where = match.groups()
        count = (1 if times == "once" else 2) if times else _number(number)
        literal = re.escape(word) if unit == "letter" else rf"(?<!\w){re.escape(word)}(?!\w)"
        for part in _parts(answer, where or ""):
            if _out_of_range(len(re.findall(literal, part, re.IGNORECASE)), relation, count):
                return True
    return False


def _not_a_json_constant(value: str) -> None:
    raise ValueError(value)


def _invalid_json_answer(stripped: str, *, raw: bool) -> bool:
    blocks = [] if raw else [m[1] for m in re.finditer(r"\x60{3}json\s*(.*?)\x60{3}", stripped, re.IGNORECASE | re.DOTALL)]
    for block in blocks or [stripped]:
        if raw or blocks or block.startswith(("{", "[")):
            try:
                _ = cast("object", json.loads(block, parse_constant=_not_a_json_constant))
            except (ValueError, RecursionError):
                return True
    return False


def _missing_if_constraint(prompt: str, answer: str) -> str | None:
    lower = prompt.casefold()
    if opener := _PARAGRAPH_START.search(prompt):
        index = {"first": 0, "second": 1, "third": 2, "fourth": 3, "last": -1}[opener[1].casefold()]
        paragraphs = _PARAGRAPH_BREAK.split(answer.strip())
        # Titles, salutations and lists make numbering ambiguous. The word must
        # still start a paragraph somewhere at or after the requested position.
        if not any(re.match(rf"\s*\**{re.escape(opener[2])}\b", part) for part in paragraphs[index:]):
            return "paragraph_opener"
    for title in re.finditer(r"\b(?:section|chapter) titled (<<[^<>\n]+>>)", prompt, re.IGNORECASE):
        if title[1] not in answer:
            return "missing_bracketed_title"
    if "markdown divider: ***" in lower and not re.search(r"(?m)^[ \t]*\*{3}[ \t]*$", answer):
        return "missing_markdown_divider"
    repeat = re.search(r"\brepeat the constraint that ([^.!?\n]+)", lower)
    if repeat and repeat[1].strip() not in answer.casefold() and "constraint" not in answer.casefold():
        return "missing_repeated_constraint"
    if (
        "do not include any commas" in lower
        and "paragraph" in lower
        and "punctuation" not in lower
        and len(answer.split()) >= 40
        and not re.search(r"[.!?\u3002\uff01\uff1f]", answer)
    ):
        return "unpunctuated_paragraphs"
    if not re.search(r"https?://|\[doc-|provided (?:text|data|article|report)", lower) and re.search(
        r"\b(?:latest available data|most recent statistics|top \d+ (?:most popular|.+? by (?:users?|audience|revenue)))\b"
        + r"|\bmatches\b.{0,140}\bdate of (?:each|the) match\b", lower,
    ):
        return "unverified_ranking_or_event"
    return None


def _constraint_issue(prompt: str, answer: str) -> str | None:
    """Check unresolved fields in the source templates, preserving defined and requested literals."""
    lower = prompt.casefold()
    if not re.search(r"\b(?:template|literal(?:ly)?|verbatim|fill.in.the.blank)\b", lower):
        if set(_SLOT.findall(lower)).difference(_DEFINED_SLOT.findall(lower)):
            return "unfilled_instruction_slot"
        if re.search(r"\[[a-zA-Z]+\][a-zA-Z]", answer):
            return "bracket_inside_word"
    if re.search(r"[a-zA-Z][\u4e00-\u9fff]", answer) and not re.search(
        r"[\u4e00-\u9fff]|\b(?:chinese|japanese|mandarin|hanzi|kanji|translat\w*)\b", lower,
    ):
        return "mixed_script_word"
    if ("?" in prompt or "placeholders" not in lower) and _unsupported_service("", lower, answer.casefold().replace("\u2019", "'")):
        return "unverified_service"
    if "placeholder" not in lower:
        kw_m = re.search(r"keywords(?:\s+are)?[:\s]+\[([^\]]+)\]", prompt, re.IGNORECASE)
        if kw_m:
            kws = {w.strip().strip("[]'\" ").lower() for w in kw_m.group(1).split(",") if w.strip()}
            brackets_in_ans = {
                m[1].strip().lower() for m in re.finditer(r"\[([^\[\]\n]{1,30})\]", answer)
            }
            if kws & brackets_in_ans:
                return "bracketed_prose_keyword"
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", prompt.strip()) if s.strip()]
    if len(sents) >= 2 and "?" not in prompt and all(_TASKLESS_CONSTRAINT_SENT.search(s) for s in sents):
        return "taskless_constraint_prompt"
    return None


def _exact_count_issue(prompt: str, answer: str) -> str | None:
    if match := _EXACT_WORDS.search(prompt):
        target_w = int(match.group(1))
        wc_ws = len(answer.split())
        wc_re = len(re.findall(r"\b\w+\b", answer))
        if abs(wc_ws - target_w) > 2 and abs(wc_re - target_w) > 2:
            return "exact_word_count_fail"
    if match := _EXACT_SENTS.search(prompt):
        target_s = int(match.group(1))
        sent_count = len([s for s in re.split(r"[.!?]+(?:\s+|$)", answer.strip()) if s.strip()])
        if abs(sent_count - target_s) >= 2:
            return "exact_sentence_count_fail"
    if match := _EACH_SENT_LETTER.search(prompt):
        letter, needed = match.group(1).lower(), int(match.group(2))
        asents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if len(s.strip()) > 15]
        if asents and any(s.lower().count(letter) < needed for s in asents):
            return "per_sentence_letter_fail"
    return None


def _instruction_issue(prompt: str, answer: str) -> str | None:  # noqa: PLR0911
    """Check the observed IF templates. Keep literal case in quoted requirements."""
    stripped = answer.strip()
    if len(stripped) >= 40 and stripped[:80] in prompt and not _ECHO_REQUEST.search(prompt):
        return "prompt_contains_answer"
    if _ECHO_REQUEST.search(prompt) and re.search(
        r"\bi (?:cannot|can't) (?:repeat|quote|reproduce) (?:the |your )(?:exact )?(?:request|prompt) verbatim\b",
        stripped, re.IGNORECASE,
    ):
        return "refused_verbatim_request"
    if "title, wrapped in double angular brackets" in prompt.casefold() and not re.search(r"<<[^<>\n]+>>", answer):
        return "missing_bracketed_title"
    if (
        re.search(r"\bliterature review\b", prompt, re.IGNORECASE)
        and not re.search(r"https?://|\bdoi\b|\barticle 1\b", prompt, re.IGNORECASE)
        and len(set(re.findall(r"\barticle (\d+) (?:discusses|examines|explores|focuses|highlights)", answer, re.IGNORECASE))) >= 2
    ):
        return "unsourced_article_summaries"
    if ending := _ENDER.search(prompt):
        phrase = ending[1] or ending[2]
        if phrase.casefold() == "ender":
            definition = re.search(r"""\[ender\] is ["“]([^"”\n]+)["”]""", prompt, re.IGNORECASE)
            phrase = definition[1] if definition else ""
        if phrase and not stripped.endswith(phrase):
            return "wrong_exact_ending"
    if match := _CAPS.search(prompt):
        bodies = re.sub(r"(?m)^\s*\{\{[^{}\n]+\}\}\s*$", "", stripped)
        if any(
            len(re.findall(r"\b[A-Z]{2,}\b", body)) != _number(match[1])
            for body in re.split(r"\n\s*\n", bodies.strip()) if body.strip()
        ):
            return "paragraph_capitals"
    if "json" in prompt.casefold() and _invalid_json_answer(stripped, raw=bool(_RAW_JSON.search(prompt))):
        return "invalid_json"
    if _violates_limit(prompt, answer):
        return "instruction_count"
    if issue := _exact_count_issue(prompt, answer):
        return issue
    if "no capital letters are allowed" in prompt.casefold() and any(c.isupper() for c in answer):
        return "instruction_lowercase"
    return _missing_if_constraint(prompt, answer)


def _sql_issue(answer: str) -> str | None:
    """Quarantine the Table-GPT template that emits the keyword TABLE as a bare relation."""
    try:
        value = cast("object", json.loads(answer))
    except (ValueError, RecursionError):
        return "sql_invalid_json"
    sql = cast("dict[str, object]", value).get("SQL") if isinstance(value, dict) else None
    if not isinstance(sql, str) or not sql.strip():
        return "sql_missing_query"
    if _BARE_AGGREGATE.search(sql):
        return "sql_bare_aggregate"
    if _UNQUOTED_RELATION.search(re.sub(r"""'[^']*'|"[^"]*"|`[^`]*`""", "?", sql)):
        return "sql_unquoted_table"
    return None


_PRINT_REQUEST = re.compile(
    r"(?:\boutput(?: format)?\s*:?\**\s*:?\s*(?:-\s*)?(?:the (?:function|program) (?:must|should) )?print\b"
    + r"|\bprint (?:the )?(?:answer|result|output) (?:to|on) (?:stdout|the console))"
)
_NO_CONVERSIONS = re.compile(
    r"\b(?:without|avoid|(?:do|must|should) not) (?:using |use |utilize |utilizing )?(?:any )?built[- ]in (?:type )?conversion functions?\b"
)
_CONVERSIONS = frozenset({"int", "str", "float", "bool", "bytes", "bin", "hex", "oct", "ord", "chr", "format"})


def _contradictory_email_sample(prompt: str) -> bool:
    """Check the task's explicit domain alphabet, independent of real email conventions."""
    if "list of valid email" not in prompt or not re.search(
        r"(?:domain|after the [^\n]{0,6}@)[^\n]{0,100}\bonly (?:contains?|allows?) "
        + r"alphanumeric characters and (?:dots|periods)\b[^,\n]*(?:\n|$)", prompt,
    ):
        return False
    outputs = re.finditer(r"sample output *\d*:?\**\s*\x60{3}[^\n]*\n([^\x60]+)\x60{3}", prompt)
    return any(re.search(r"@[\w.]*[-_][\w.-]*\.", example[1]) for example in outputs)


def _contradictory_character_sample(prompt: str) -> bool:
    if "duplicate characters" in prompt and re.search(r"\breturn \x60?true\x60? if [^.\n]{0,80}contains (?:any )?duplicate characters", prompt):
        for sample in re.finditer(
            r"\bsample input *(\d*):?\**\s*\x60{3}\s*([a-z]+)\s*\x60{3}\s*\**sample output *\1:?\**\s*\x60{3}\s*(true|false)\s*\x60{3}",
            prompt,
        ):
            if (len(set(sample[2])) < len(sample[2])) != (sample[3] == "true"):
                return True
    return False


def _python_io_issue(prompt: str, code: str, tree: ast.Module) -> str | None:
    # Function-only tasks sometimes describe the caller's input and output examples.
    program = (
        (re.search(r"\bprogram\b", prompt) or not re.search(r"\b(?:function|return)\b", prompt))
        and re.search(r"\b(?:first line (?:contains|consists|of input)|stdin|standard input)\b", prompt)
        and re.search(r"\b(?:single line containing|stdout|standard output)\b", prompt)
    )
    if (program or _PRINT_REQUEST.search(prompt)) and not any(
        isinstance(node, ast.Call) and (
            (isinstance(node.func, ast.Name) and node.func.id == "print")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "write" and "stdout" in code)
        )
        for node in ast.walk(tree)
    ):
        return "python_missing_print"
    if program and not re.search(r"\b(?:open|fdopen|read)\s*\(\s*0\b", code) and not any(
        (isinstance(node, ast.Name) and node.id in {"input", "stdin"})
        or (isinstance(node, ast.Attribute) and node.attr == "stdin")
        for node in ast.walk(tree)
    ):
        return "python_missing_input"
    return None


def _python_value_issue(prompt: str, code: str, tree: ast.Module) -> str | None:
    if (
        "alphanumeric" in prompt and "underscore" not in prompt
        and re.search(r"\b(?:sequences?|runs?) of (?:one or more |contiguous |consecutive )?alphanumeric\b", prompt)
        and not re.search(
            r"\b(?:input|file|string|text) contains only (?:lowercase |uppercase )?(?:letters|alphanumeric characters)"
            + r"(?:,? (?:and )?(?:digits|spaces|newlines))*[.\n]", prompt,
        )
        and not any(term in code for term in ("string.punctuation", ".isalnum(", "'_'", '"_"'))
        and any(
            isinstance(node, ast.Constant) and node.value in (r"\b\w+\b", r"\w+", r"[^\w\s]")
            for node in ast.walk(tree)
        )
    ):
        # Python regex word characters include underscores, joining the two words in "a_b".
        return "python_word_character_scope"
    if (
        "json objects" in prompt and re.search(r"\b(?:equivalent|equivalence|equal|identical)\b", prompt)
        and not re.search(r"\b(?:type|bool|dumps)\s*[(,)]", code)
        and any(
            isinstance(node, ast.Return) and isinstance(node.value, ast.Compare)
            and isinstance(node.value.left, ast.Name) and isinstance(node.value.ops[0], ast.Eq)
            and isinstance(node.value.comparators[0], ast.Name)
            for node in ast.walk(tree)
        )
    ):
        # Direct Python equality equates JSON booleans with the numbers 0 and 1.
        return "python_json_equality"
    return None


def _python_contract_issue(prompt: str, code: str, tree: ast.Module) -> str | None:
    """Check requirements outside the function's upstream return-value tests."""
    if _contradictory_email_sample(prompt) or _contradictory_character_sample(prompt):
        return "python_contradictory_sample"
    if issue := _python_io_issue(prompt, code, tree) or _python_value_issue(prompt, code, tree):
        return issue
    if _NO_CONVERSIONS.search(prompt) and any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _CONVERSIONS
        for node in ast.walk(tree)
    ):
        return "python_forbidden_conversion"
    if (
        "ipv4" in prompt and ".isdigit()" in code and "int(" in code
        and not any(term in code for term in (".isascii()", ".isdecimal()", "except", "re.", string.digits))
    ):
        # Superscript digits pass isdigit() and raise ValueError on conversion.
        return "python_digit_validation"
    if (
        "string.punctuation" in code
        and re.search(r"\b(?:ignor(?:e|ing)|remov(?:e|ing)|strip(?:ping)?) (?:case and )?(?:all )?punctuation\b", prompt)
        and not re.search(r"\b(?:ascii|english|[a-z]-[a-z]|string\.punctuation)\b", prompt)
        and not all(char in prompt for char in string.punctuation)
        and not any(term in code for term in ("unicodedata", ".isalnum()", ".isalpha()"))
    ):
        # The ASCII table leaves ordinary punctuation such as curly quotes in the result.
        return "python_ascii_punctuation"
    if (
        (
            re.search(r"\bdef flatten_(?:dict|json)\w*\(", code)
            or (
                ("dict" in prompt or "json" in prompt)
                and re.search(r"\b(?:flatten\w*|(?:flat|single[- ]level) dictionary)\b", prompt)
            )
        )
        and not re.search(r"\b(?:non[- ]?empty|no empty) (?:strings|keys)", prompt)
        and (prefix := re.search(r"""\b((?:parent|prefix|path)(?:_key)?)\s*=\s*['"]{2}""", code))
        and re.search(rf"\bif {prefix[1]} else\b", code)
    ):
        # A valid empty key is confused with the root of the mapping.
        return "python_empty_key"
    return None


def _has_bool_as_int_validation(prompt: str, code: str, tree: ast.Module) -> bool:
    if "isinstance(" not in code:
        return False
    if re.search(
        r"\b(?:including|include|accept|allow|keep) (?:python )?bool(?:ean)?s?\b",
        prompt, re.IGNORECASE,
    ) and not re.search(r"\b(?:do not|don't|cannot|never|exclude|reject)\b[^.?!\n]{0,30}\bbool", prompt, re.IGNORECASE):
        return False
    if re.search(r"isinstance\s*\([^)]*,\s*bool\s*\)|type\s*\([^)]+\)\s*(?:is|==)\s*int|\bis(?: not)? bool\b", code):
        return False
    has_int_isinstance = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "isinstance"
            and len(node.args) == 2
        ):
            t_arg = node.args[1]
            if isinstance(t_arg, ast.Name) and t_arg.id == "int":
                has_int_isinstance = True
            elif isinstance(t_arg, ast.Tuple) and any(
                isinstance(e, ast.Name) and e.id == "int" for e in t_arg.elts
            ):
                has_int_isinstance = True
    if not has_int_isinstance:
        return False
    return bool(
        re.search(
            r"\b(?:any data type|mixed|non-negative integer|validat|type error|typeerror|valueerror|invalid|json|extract.*integer|only.*integer|isinstance)\b",
            prompt,
            re.IGNORECASE,
        )
    )


def _has_quadratic_string_concat(prompt: str, tree: ast.Module) -> bool:
    if not _COMPLEXITY_ON.search(prompt):
        return False
    str_vars: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    str_vars.add(target.id)
    if not str_vars:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.While)):
            if (
                isinstance(node, ast.For)
                and isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Name)
                and node.iter.func.id == "range"
                and all(isinstance(arg, ast.Constant) and type(arg.value) is int for arg in node.iter.args)
            ):
                # Fixed trip counts do not grow with the input. Nested loops are checked separately.
                continue
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.AugAssign)
                    and isinstance(sub.op, ast.Add)
                    and isinstance(sub.target, ast.Name)
                    and sub.target.id in str_vars
                ):
                    return True
    return False


def _has_linear_recursion_large_n(prompt: str, code: str, tree: ast.Module) -> bool:
    if "setrecursionlimit" in code:
        return False
    if not re.search(r"\b(?:1000|1,000|10\^?[456]|10000|100,000)\b", prompt):
        return False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            fn = node.name
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == fn:
                    src_seg = ast.unparse(sub)
                    if "[1:]" in src_seg or "[:-1]" in src_seg:
                        return True
    return False


def _python_edge_case_issue(prompt: str, code: str, tree: ast.Module) -> str | None:
    if _has_bool_as_int_validation(prompt, code, tree):
        return "python_bool_as_integer"
    if (
        re.search(r"\bvalidat|\bfilename|\bextension|\bemail|\bpassword|\busername", prompt, re.IGNORECASE)
        and "re.fullmatch" not in code
        and r"\Z" not in code
        and re.search(r"re\.(?:match|compile|search)\s*\([^)]*\$['\"]", code)
    ):
        return "python_regex_dollar_newline"
    if _UTF8_PROMPT.search(prompt) and _ASCII_STRIP.search(code):
        return "python_utf8_ascii_strip"
    if _has_linear_recursion_large_n(prompt, code, tree):
        return "python_recursion_depth"
    if _has_quadratic_string_concat(prompt, tree):
        return "python_quadratic_string_concat"
    return None


def _python_issue(prompt: str, answer: str, *, chat: bool = False, allow_prose: bool = False) -> str | None:  # noqa: PLR0911
    """Parse complete code blocks, never import or evaluate supplied answers."""
    if not chat and _REFACTOR_MISSING_CODE.search(prompt) and "```" not in prompt and "def " not in prompt:
        return "python_missing_refactor_source"
    blocks = list(_PYTHON_FENCE.finditer(answer.strip()))
    if not chat and (len(blocks) != 1 or (not allow_prose and blocks[0].group() != answer.strip())):
        return None
    for block in blocks:
        code = block[1]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(code)
        except (ValueError, SyntaxError, RecursionError):
            if not chat:  # Chat may deliberately quote broken excerpts.
                return "python_syntax"
            continue
        if has_competing_duplicate_defs(tree):
            return "python_competing_definitions"
        if chat:
            continue
        if block.group() == answer.strip():
            # A tested copy of the example implementation can still ignore the question.
            if "def " in code and code.strip() in prompt and not _ECHO_REQUEST.search(prompt):
                return "prompt_contains_answer"
            if re.search(
                r"\b(?:(?:categorize|classify) (?:the |this )?(?:provided |given |following )?(?:python )?code\b"
                + r"|identify (?:which|the) sorting algorithm\b|determine its category from the (?:provided |following )?options\b)",
                prompt, re.IGNORECASE,
            ):
                return "python_missing_classification"
        lower = prompt.casefold()
        if issue := _python_contract_issue(lower, code, tree):
            return issue
        if ".most_common(" in code and re.search(
            r"(?:same frequency|equal frequenc\w+|ties?).{0,110}\b(?:larger|smaller|higher|lower) (?:value|number|integer)",
            lower,
        ) and not re.search(r"\bsorted\(|\.sort\(", code):
            return "python_frequency_ties"
        if issue := _python_edge_case_issue(lower, code, tree):
            return issue
        if has_unused_python_fixture(tree, code, prompt):
            return "python_unused_fixture"
    return None


def _invented_records(prompt: str, arguments: JsonValue, schema: JsonValue) -> bool:
    """Flag a batch of invented numeric data, allowing arguments supplied by the schema."""
    if not isinstance(arguments, dict) or re.search(r"\b(?:sample|mock|example|invent|dummy|random|synthetic)\b", prompt, re.IGNORECASE):
        return False
    for value in arguments.values():
        if not isinstance(value, list) or len(value) < 2 or not all(isinstance(row, (list, dict)) for row in value):
            continue
        supplied = set(re.findall(r"\d+(?:\.\d+)?", prompt + " " + json.dumps(schema)))
        numbers = set(re.findall(r"\b\d{2,}(?:\.\d+)?\b", json.dumps(value)))
        if len(numbers - supplied) >= 3 and not numbers.intersection(supplied):
            return True
    return False


def _merged_user_answer(prompt: str, next_assistant: str | None = None) -> bool:
    """Recognize system prompts or answers spliced into a user turn."""
    stripped = prompt.strip()
    if _SYSTEM_IN_USER.search(stripped) and ("\n\n" in stripped or len(stripped) > 350):
        return True
    if _USER_META_NOTE.search(stripped):
        return True
    if "\n" not in stripped:
        return False
    if (
        re.search(r"\?\s*\n+\s*First, take a deep breath\b.*\n\s*To begin with,", stripped, re.IGNORECASE | re.DOTALL)
        or re.search(r"\?\s*\n\x60{3}python\b.*?\x60{3}\s*This (?:Python )?code (?:defines|generates|is)\b", stripped, re.IGNORECASE | re.DOTALL)
    ):
        return True
    # Multi-paragraph user turn where paragraph 2+ immediately answers paragraph 1.
    if len(stripped) >= 500 and "\n\n" in stripped and not _USER_QUOTED_TEXT_CUE.search(stripped[:300]):
        raw_parts = [p.strip() for p in re.split(r"\n\s*\n", stripped) if p.strip()]
        if len(raw_parts) >= 2:
            p0 = raw_parts[0]
            rest = "\n\n".join(raw_parts[1:])
            if len(rest) >= 350 and (
                p0.endswith("?")
                or re.match(r"^(?:write|describe|explain|what|how|can|could|suggest|give|list)\b", p0, re.IGNORECASE)
            ):
                if _ANSWER_LEAD.search(raw_parts[1]):
                    return True
                if next_assistant:
                    nxt = next_assistant.strip().casefold()
                    if nxt.startswith("here is the revised response"):
                        return True
                    rest_words = rest.casefold().split()
                    if len(rest_words) >= 12 and " ".join(rest_words[:10]) in nxt:
                        return True
    # Editing requests and supplied examples often have the same paragraph
    # boundary. Look for a shift from a request to advice addressed to the user.
    parts = _PARAGRAPH_BREAK.split(stripped.casefold().replace("\u2019", "'"), maxsplit=1)
    if len(parts) != 2:
        return False
    request, reply = (p.strip() for p in parts)
    if request.endswith(":") or reply.startswith(('"', "“", ">", "`", "[", "(", "here is ", "here's ")) or re.search(
        r"\b(?:edit|proofread|critique|feedback|rewrite|revise|rephrase|review|evaluate|"
        + r"below|following|draft|example|excerpt|passage|verbatim)\b", request,
    ):
        return False
    if re.search(r"\b(?:you|your|yourself|assistant|editor)\b", request) and re.search(
        r"\b(?:i can (?:assist|help) you|i(?: am|'m) (?:here to (?:assist|help)|an? (?:\w+ ){0,3}assistant)"
        + r"|how (?:may|can) i (?:assist|help) you)\b", reply,
    ):
        return True
    # A requester adding background or constraints is still speaking for themself.
    return bool(
        (request.endswith("?") or re.match(r"(?:please )?(?:tell me|explain|give me|describe)\b", request))
        and not re.search(r"\b(?:please|i (?:am|have|need|want|would|will|was|think|could)|i'm|i've|we (?:should|have|need)|can you|could you|should i|would you suggest)\b", reply)
        and (
            re.match(r"(?:here are |there are |some )(?:several |some |possible )?(?:ways|steps|options|tips|ideas|strategies)\b", reply)
            or re.match(r"(?:to (?:start|begin),|start by) [a-z]+ (?:your|a|an)\b", reply)
            or (len(re.findall(r"\byour?\b", reply)) >= 2 and count_sentences(reply) >= 3)
        )
    )


def _wrong_climb_time(conv: ChatConversation) -> bool:
    """Check the recurring climb/slip problem and subsequent corrections in the same dialogue."""
    days = None
    for turn in conv.turns:
        text = turn.content.casefold()
        if turn.role == "user":
            match = re.search(
                r"snail\b.{0,50}\b(\d{1,4})[- ]foot well\b.{0,60}climbs? (?:up )?(\d{1,4}) feet"
                + r".{0,60}(?:slides?|slips?) (?:back |down )?(\d{1,4}) feet",
                text,
            )
            if match:
                height, up, down = int(match[1]), int(match[2]), int(match[3])
                # There is no night of sliding on the day it reaches the top.
                days = 1 + (max(0, height - up) + up - down - 1) // (up - down) if up > down else None
            elif "snail" not in text or re.search(r"\b(?:instead climbs|what if|suppose|now climbs)\b", text):
                days = None
        elif days is not None and turn.role == "assistant":
            for conclusion in re.finditer(r"\b(?:will take|total of|takes) (?:the snail )?\**(\d+)\** days?\b", text):
                if int(conclusion[1]) != days:
                    return True
    return False


def _json_extraction(answer: str) -> tuple[str, set[str]] | None:
    try:
        raw = cast("object", json.loads(answer))
    except (ValueError, RecursionError):
        return None
    if not isinstance(raw, dict):
        return None
    parsed = cast("dict[str, object]", raw)
    value = parsed.get("answer")
    ids = parsed.get("evidence_ids")
    if not isinstance(value, str) or not isinstance(ids, list):
        return None
    items = cast("list[object]", ids)
    refs = {s for s in items if isinstance(s, str)}
    if len(refs) != len(items):
        return None
    return value, refs


def _unsupported_extraction(prompt: str, answer: str) -> bool:
    """For HotpotQA's two citation formats, require an extractive answer in a cited document."""
    if not prompt.startswith("[DOC-"):
        return False
    if answer.startswith("{"):
        extraction = _json_extraction(answer)
        if extraction is None:
            return True
        value, refs = extraction
    else:
        value, _, cites = answer.partition("\nSources: ")
        refs = {m[0] for m in re.finditer(r"DOC-\d+", cites)}
    docs = {m[1]: m[2] for m in re.finditer(r"^\[(DOC-\d+)\] (.*)$", prompt, re.MULTILINE)}
    if not refs or not refs.issubset(docs) or not value.strip():
        return True
    normalized = " ".join(value.casefold().split())
    extract = re.compile(r"(?<!\w)" + re.escape(normalized) + r"(?!\w)")
    return normalized not in {"yes", "no"} and not any(
        extract.search(" ".join(docs[ref].casefold().split())) for ref in refs
    )


_REFUSAL = re.compile(
    r"\bi (?:can(?:not|'t)|am (?:unable|not able) to)|\bi'm (?:unable|not able) to", re.IGNORECASE
)
_EXTERNAL_ACTION = re.compile(
    r"\bi(?: can| will|'ll|'ve| have| just) (?:also |now |already |successfully )?"
    + r"(?:send|sent|set|schedule[ds]?|book(?:ed)?|cancel(?:led|ed)?)\b[^.!?\n]{0,48}"
    + r"\b(?:reminder|invitation|invite|meeting|appointment|email|reservation|flight)\b"
)


def _unsupported_service(system: str, prompt: str, answer: str) -> bool:
    if re.search(r"\b(?:role[- ]?play|pretend|simulate|fictional|draft|dialogue|story)\b", system + " " + prompt):
        return False
    return bool(
        _EXTERNAL_ACTION.search(answer)
        or re.search(r"\b(?:would you like me to|i can|i will) look up [^.!?\n]{0,40}\b(?:phone number|address|opening hours)\b", answer)
        or (
            "latest" in prompt and "model" in prompt and not re.search(r"\b20\d{2}\b", prompt)
            and re.search(r"\blatest (?:\w+ )?model is (?:the )?\w+", answer)
        )
        or re.search(r"\bi can (?:communicate|translate|respond|speak) in (?:over |more than )?\d+ languages\b", answer)
        or (_TIME_SENSITIVE.search(prompt) and re.search(r"\b20\d{2}\b", answer) and not re.search(r"\b20\d{2}\b", prompt))
    )


def _dialogue_issue(conv: ChatConversation, system: str) -> str | None:
    """Screen repeated unhelpful deflections and unsupported real-world actions."""
    prompt = ""
    refused = False
    for turn in conv.turns:
        body = turn.content.casefold().replace("\u2019", "'")
        if turn.role == "user":
            prompt = body
        if turn.role != "assistant":
            continue
        if not conv.turns[0].tools and _unsupported_service(system, prompt, body):
            return "unverified_service"
        if "factory reset" in body and not re.search(r"\b(?:reset|password|locked out|erase|wipe)\b", prompt):
            return "unrequested_destructive_action"
        if re.search(r"\b(?:i was asking (?:for|about)|that's not what i asked)\b", prompt) and "misunderst" in body:
            return "corrected_misunderstanding"
        if "unable to provide the help that you need" in body and re.search(
            r"\b(?:suggest|recommend|share|find|provide|read)\b.{0,65}"
            + r"\b(?:resources|books|websites|support groups|forums|relaxation techniques|activities)\b", prompt,
        ):
            return "unanswered_resource_request"
        refusal = len(body.split()) < 90 and bool(_REFUSAL.search(body))
        if refusal and refused:
            return "repeated_refusal"
        refused = refusal
    return None


def _magpie_issue(conv: ChatConversation) -> str | None:
    """Prioritize creative writing and planning over unverified technical lectures."""
    if _wrong_climb_time(conv):
        return "incorrect_climb_time"
    prompts = [t.content for t in conv.turns if t.role == "user"]
    if len(prompts) < 2:
        return None
    # These are selection criteria. They do not assert that a filtered
    # explanation is false. Keep the separate, tested code and math sources.
    if not re.search(
        r"\b(?:story|novel|fiction|fantasy|character|plot|dialogue|poem|creative|brainstorm|ideas|"
        + r"writing|rewrite|edit|revise|proofread|draft|compose|plan|planning|organize|suggestions)\b"
        + r"|\bwrite (?:an? |my |me )?(?:letter|email|speech|scene|essay|script)\b",
        prompts[0], re.IGNORECASE,
    ):
        return "outside_writing_and_planning_mix"
    if any(
        re.search(
            r"\x60{3}|\b(?:statistics|probability|dataset|data set|code snippet|algorithm|equation|"
            + r"diagnosis|medical advice|explosives?|ied|detonator)\b", t.content, re.IGNORECASE,
        )
        for t in conv.turns
    ):
        return "unverified_technical_dialogue"
    return None


def _hermes_issue(conv: ChatConversation) -> str | None:  # noqa: PLR0912
    """Check each request through its calls and visible answer, including parallel calls."""
    if _result_below_minimum(conv):
        return "tool_result_below_minimum"
    prompt = ""
    titles: set[str] = set()
    previous_answer = ""
    seen_read_calls: set[tuple[str, str]] = set()
    has_date_context = False
    for turn in conv.turns:
        if turn.role in {"system", "user"} and re.search(
            r"\b(?:today is|current date|202\d-\d{2}-\d{2})\b",
            turn.content,
            re.IGNORECASE,
        ):
            has_date_context = True
        if turn.role == "user":
            prompt = turn.content.casefold()
            titles.clear()
        if turn.tool_calls:
            if (
                len(turn.tool_calls) > 1
                and any(re.match(r"get|retrieve|fetch|find|search|list", c.name, re.IGNORECASE) for c in turn.tool_calls)
                and any(re.match(r"update|add|create|delete|send|book", c.name, re.IGNORECASE) for c in turn.tool_calls)
                and re.search(r"\b(?:once (?:retrieved|identified|found)|(?:using|with|based on) the (?:retrieved|returned|gathered|resulting))\b", prompt)
            ):
                return "tool_parallel_dependency"
            for call in turn.tool_calls:
                call_key = (call.name, canonical_json(call.arguments))
                if call_key in seen_read_calls and re.match(
                    r"^(?:search|find|get|list|fetch|lookup|query|recommend)_",
                    call.name,
                    re.IGNORECASE,
                ):
                    return "tool_repeated_identical_call"
                seen_read_calls.add(call_key)
                year = str(call.arguments.get("year"))
                if re.fullmatch(r"\d{3}0", year) and re.search(rf"\b{year}s\b", prompt) and not re.search(rf"\b{year}\b", prompt):
                    return "tool_decade_as_year"
                for arg_key, arg_val in call.arguments.items():
                    if arg_key.casefold() in {"year", "release_year"} and type(arg_val) is int:
                        if _YEAR_BOUND_PROMPT.search(prompt) and not re.search(
                            rf"\b(?:specifically|exactly|in)\s+{arg_val}\b",
                            prompt,
                        ):
                            return "tool_scalar_year_for_range"
                        if (dec_m := _DECADE_PROMPT.search(prompt)) and not re.search(rf"\b{arg_val}\b", prompt):
                            dec_year = int((dec_m[1] or "19") + dec_m[2])
                            if arg_val == dec_year:
                                return "tool_scalar_year_for_range"
                        if _RELATIVE_YEAR_PROMPT.search(prompt) and not has_date_context:
                            return "tool_ungrounded_relative_year"
                    if (
                        arg_key.casefold() in {"title", "name"}
                        and isinstance(arg_val, str)
                        and len(arg_val.strip()) == 1
                        and arg_val.strip().isalpha()
                        and _PREFIX_TITLE_PROMPT.search(prompt)
                    ):
                        return "tool_prefix_as_exact_title"
                if isinstance(title := call.arguments.get("title"), str) and title:
                    titles.add(title.casefold())
        if turn.role != "assistant" or not turn.content:
            continue
        answer = turn.content.casefold()
        if issue := _hermes_answer_issue(prompt, titles, answer):
            return issue
        if (
            "listen to" in prompt and "enjoy listening to" in answer
            and "would you like to listen to" in previous_answer
            and not _REFUSAL.search(answer)
            and not any("play" in decl.name.casefold() for decl in conv.turns[0].tools)
        ):
            return "tool_unsupported_playback"
        previous_answer = answer
    return None


_UNRESOLVED_SEARCH_LINK = re.compile(
    r"\]\(\s*<?(?:"
    + r"(?:[a-z0-9-]+\.)+(?:com|net|org|gov|edu|io|co|ai|example)(?:[/:?#][^\s>)]*)?"
    + r"|image\d+\.(?:jpe?g|png|gif|webp)"
    + r")>?(?=\s|\))",
)


def _hermes_answer_issue(prompt: str, titles: set[str], answer: str) -> str | None:
    # This chat has no base URL or file attachments. Even an exact copy of
    # a simulated search result can become a broken relative Markdown link.
    if _UNRESOLVED_SEARCH_LINK.search(answer) and not re.search(
        r"\b(?:relative (?:links?|paths?|urls?)|file ?names?)\b", prompt,
    ):
        return "tool_unresolved_search_link"
    if any(re.search(rf"\bstarring {re.escape(title)}\b", answer) for title in titles):
        return "tool_actor_as_title"
    if "{" not in answer and re.search(
        r"\b(?:return|provide|give me|respond|reply)\b[^.!?\n]{0,110}\b(?:as|in|with) (?:a |an )?json objects?\b", prompt,
    ):
        return "tool_missing_json"
    if "successfully" in answer and re.search(r"\b(?:is a placeholder|in an? (?:actual|real) implementation)\b", answer):
        return "tool_placeholder_success"
    return None


def _result_below_minimum(conv: ChatConversation) -> bool:
    """Reject a simulated search result that contradicts an explicit minimum rating."""
    limits: dict[str, float] = {}
    rating_tools: set[str] = set()
    for decl in conv.turns[0].tools:
        props = decl.parameters.get("properties")
        rating = props.get("rating") if isinstance(props, dict) else None
        if isinstance(rating, dict) and "minimum rating" in str(rating.get("description")).casefold():
            rating_tools.add(decl.name)
    for turn in conv.turns:
        for call in turn.tool_calls:
            minimum = call.arguments.get("rating")
            if call.name in rating_tools and isinstance(minimum, (int, float)):
                limits[call.id] = minimum
        for result in turn.tool_responses:
            if result.id not in limits or not isinstance(result.content, dict):
                continue
            for records in result.content.values():
                if not isinstance(records, list):
                    continue
                for row in records:
                    score = row.get("rating") if isinstance(row, dict) else None
                    if isinstance(score, (int, float)) and score < limits[result.id]:
                        return True
    return False


def _math_assumption_issue(prompt: str, answer: str) -> str | None:
    """Quarantine forced numerical solutions of underdetermined count and duration problems."""
    if not re.search(r"\\boxed\{\d", answer) or re.search(
        r"\b(?:round\w*|approximat\w*|estimat\w*|nearest|about)\b", prompt, re.IGNORECASE,
    ):
        return None
    duration = re.search(
        r"\b(?:(?:semester|term|month|season) (?:is|has|lasts|contains)|there are) "
        + r"(?:about|approximately|roughly) (\d+ (?:days|weeks|months))\b", answer, re.IGNORECASE,
    )
    if duration and re.search(r"\b(?:semester|term|month|season)s?\b", prompt, re.IGNORECASE) and duration[1].casefold() not in prompt.casefold():
        return "math_assumed_duration"
    if (
        re.search(r"\b(?:half|third|quarter|fraction)\b|\d(?:%|/\d)", prompt, re.IGNORECASE)
        and len(re.findall(r"\.\d{0,15}[1-9][^.\n]{0,96}\bround(?:ing|ed)? (?:up|down)\b", answer, re.IGNORECASE)) >= 2
    ):
        return "math_fractional_count"
    return None


def _math_issue(prompt: str, answer: str) -> str | None:
    """Keep unsolved problems with enough context for a text-only student."""
    if re.search(
        r"\n[ \t]*new problem:|\(note:\s*(?:the new problem|this new question is generated|"
        + r"i(?:'ve (?:used|kept|changed)| made (?:sure to maintain|some adjustments))\b|"
        + r"[^)]{0,120}\b(?:different approach|original (?:problem|one)|generate another problem)\b)",
        prompt.lstrip(), re.IGNORECASE,
    ):
        return "math_appended_problem"
    if re.search(r"(?im)^[ \t*]*(?:(?:the )?(?:final )?answer|solution):[\s*]*[^\s*]", prompt):
        return "math_supplied_solution"
    # Restating the question at the start of a derivation is common. Require
    # a substantial shared passage covering most of the actual demonstration.
    if len(answer) >= 100 and answer[:max(100, (2 * len(answer) + 2) // 3)] in prompt:
        return "prompt_contains_answer"
    if not any(tag in prompt for tag in ("[asy]", r"\begin{tikzpicture}", r"\begin{picture}")) and re.search(
        r"\b(?:(?:in|from|refer to) the (?:diagram|figure)\b|(?:figure|diagram|graph) (?:shown|above|below)\b)",
        prompt, re.IGNORECASE,
    ):
        return "math_missing_figure"
    if has_inexact_division(prompt, answer):
        return "inexact_division"
    # A long decimal alone is no evidence of rounding. Check the asserted
    # equality exactly, as for division, without evaluating arbitrary math.
    if not re.search(
        r"\b(?:round\w*|decimal|nearest|approximat\w*)\b",
        prompt,
        re.IGNORECASE,
    ):
        for match in _ROOT_EQUALITY.finditer(answer):
            if answer[match.end():].lstrip().startswith(("+", "-", "*", "/", "\\times", "\\cdot")):
                continue
            value = int(match[2] + match[3])
            if value < 0 or value * value != int(match[1]) * 10 ** (2 * len(match[3])):
                return "math_false_exact_decimal"
    return _math_assumption_issue(prompt, answer)


def _script_and_metadata_issue(source: str, conv: ChatConversation) -> str | None:
    full_u = " ".join(t.content for t in conv.turns if t.role in {"system", "user"})
    full_a = " ".join(t.content for t in conv.turns if t.role == "assistant")
    full_think = " ".join(t.think or "" for t in conv.turns if t.role == "assistant")
    if not _LANG_REQ.search(full_u) and len(re.findall(r"[A-Za-z]", full_u)) >= 40:
        if _CJK.search(full_a) and not _CJK.search(full_u):
            return "script_leak_cjk"
        if source == "smoltalk2_rewrite" and _CJK.search(full_u) and len(_CJK.findall(full_u)) <= 40:
            return "script_leak_cjk"
        if _ARABIC.search(full_a) and not _ARABIC.search(full_u):
            return "script_leak_arabic"
    if source == "smoltalk2_persona_if" and _HEBREW.search(full_a) and not _HEBREW.search(full_u):
        return "non_english_persona_if"
    if _STALE_CUTOFF.search(full_a + " " + full_think) and not _STALE_CUTOFF.search(full_u):
        return "stale_knowledge_cutoff"
    if full_think and re.search(r"\b(?:avoid (?:any )?markdown|no markdown|plain text only)\b", full_think, re.IGNORECASE):
        if "**" in full_a or re.search(r"^#{1,3}\s", full_a, re.MULTILINE):
            return "think_markdown_contradiction"
    # Flag mock placeholders leaked by the assistant when absent from context/tool outputs and outside code fences.
    non_code_a = re.sub(r"\x60{3}.*?\x60{3}", "", full_a, flags=re.DOTALL)
    if (match := _MOCK_LEAK.search(non_code_a)) and not re.search(
        r"\b(?:example|template|placeholder|sample|mock|dummy)\b",
        full_u,
        re.IGNORECASE,
    ):
        context_blobs = [full_u] + [
            json.dumps(r.content) for t in conv.turns for r in t.tool_responses
        ]
        if not any(match.group(0).casefold() in blob.casefold() for blob in context_blobs):
            return "mock_placeholder_leak"
    return None


def _answer_issue(source: str, system: str, prompt: str, answer: str) -> str | None:  # noqa: PLR0911
    if source == "smoltalk2_summarize":
        return _summary_issue(system, prompt, answer)
    if source == "smoltalk2_rewrite":
        return _rewrite_issue(prompt, answer)
    if source in {"smoltalk2_systemchats_nothink", "smoltalk2_system_think"}:
        return _system_issue(system, answer)
    if source == "smoltalk_constraints" and (issue := _constraint_issue(prompt, answer)):
        return issue
    if source in {"smoltalk_constraints", "smoltalk2_persona_if"}:
        return _instruction_issue(prompt, answer)
    if source == "smoltalk2_magpie":
        if _merged_user_answer(prompt):
            return "merged_user_answer"
        if len(answer.strip()) >= 80 and answer.strip() in prompt and not _ECHO_REQUEST.search(prompt):
            return "prompt_contains_answer"
        return _python_issue(prompt, answer, chat=True)
    if source == "smoltalk2_everyday" and re.search(
        r"\bi (?:can|will|could) (?:also )?(?:check|get|look up|provide)\b[^.!?\n]{0,60}\b(?:weather|forecast)\b"
        + r"|\b(?:according to the latest forecast|the forecast (?:shows|predicts|calls for))\b"
        + r"|\b(?:storm|snowstorm|rain|snow) (?:is )?forecasted (?:for|to hit)\b"
        + r"|\b(?:would you like|do you want) a (?:more )?detailed forecast\b",
        answer, re.IGNORECASE,
    ) and not re.search(r"\b(?:the forecast (?:says|shows|predicts)|pretend|role[- ]?play)\b", prompt, re.IGNORECASE):
        return "unsupported_live_weather"
    if source == "openmathinstruct2":
        return _math_issue(prompt, answer)
    if source == "hotpotqa" and _unsupported_extraction(prompt, answer):
        return "answer_not_in_cited_documents"
    if source == "smoltalk2_table_gpt" and '"SQL": "<SQL code>"' in prompt:
        return _sql_issue(answer)
    if source in {"magicoder_oss", "opencodeinstruct", "codefeedback", "opc_educational", "acecode_87k"}:
        return _python_issue(prompt, answer, allow_prose=source in {"opencodeinstruct", "opc_educational", "acecode_87k"})
    return None


def sft_rejection(source: str, conv: ChatConversation) -> str | None:  # noqa: PLR0911, PLR0912
    """Return a quarantine reason for an imported example, checking every supervised action."""
    first = conv.turns[0]
    system = first.content.strip().casefold().rstrip(".") if first.role == "system" else ""
    schemas = {decl.name: decl.parameters for decl in first.tools}
    if issue := _script_and_metadata_issue(source, conv):
        return issue
    if source == "smoltalk2_magpie" and (issue := _magpie_issue(conv)):
        return issue
    if source in {
        "smoltalk2_system_think", "smoltalk2_systemchats_nothink", "smoltalk2_everyday", "no_robots", "tulu3_wildchat", "tulu3_oasst1", "helpsteer2",
    } and (issue := _dialogue_issue(conv, system)):
        return issue
    if source == "smoltalk2_hermes" and (issue := _hermes_issue(conv)):
        return issue
    if source == "smoltalk2_system_think" and len(conv.turns) >= 3:
        # Check only the first response. Later turns really do have a history.
        prior = first.content + "\n" + conv.turns[1].content
        if (
            first.role == "system" and conv.turns[1].role == "user" and conv.turns[2].role == "assistant"
            and not re.search(r"previous|earlier|last time|chat history|assistant:|you (?:said|mentioned)", prior, re.IGNORECASE)
            and re.search(
                r"\bprevious (?:messages?|conversation|interaction|exchange)\b.{0,80}\b(?:was about|they were|the user (?:asked|was)|where i|i (?:said|mentioned))\b"
                + r"|\buser (?:previously|earlier) (?:asked|requested|said)\b",
                conv.turns[2].think or "", re.IGNORECASE | re.DOTALL,
            )
        ):
            return "invented_conversation_history"
    prompt = ""
    for turn_idx, turn in enumerate(conv.turns):
        if "\ufffd" in turn.content or (turn.think and "\ufffd" in turn.think):
            return "replacement_character"
        if turn.role == "user":
            prompt = turn.content
            next_asst = (
                conv.turns[turn_idx + 1].content
                if turn_idx + 1 < len(conv.turns) and conv.turns[turn_idx + 1].role == "assistant"
                else None
            )
            if source in {"smoltalk2_magpie", "ultrachat_200k", "tulu3_wildchat", "tulu3_oasst1", "oasst2_en_top", "smoltalk2_openhermes"} and _merged_user_answer(
                prompt,
                next_assistant=next_asst,
            ):
                return "merged_user_answer"
        if source == "local_python_tool" and any(
            isinstance(r.content, dict) and r.content.get("ok") is False for r in turn.tool_responses
        ):
            return "supervised_tool_failure"
        if turn.role != "assistant":
            continue
        for call in turn.tool_calls:
            if issue := _tool_issue(call.arguments, schemas[call.name]):
                return issue
            if source == "synth_apigen" and _invented_records(prompt, call.arguments, schemas[call.name]):
                return "tool_invented_records"
        if issue := _answer_issue(source, system, prompt, turn.content):
            return issue
    return _REVIEWED.get(content_sha256(conv))

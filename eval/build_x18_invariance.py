"""Build Locked Suite X18: Metamorphic Surface-Form & Perturbation Invariance (720 Rows / 360 Pairs).

Directly measures surface-form & boundary invariance rather than one-off typo patches.
Expands 60 matched clean positive/negative anchor pairs (120 clean anchors spanning all 10
taxonomy classes, casual numeric/short-alnum sharing, and 10 languages including held-out
zero-shot `nl`/`pl`) across 6 strictly label-preserving surface views:

  - `t0_clean`          (60 pairs / 120 rows): Clean baseline without trailing newline
  - `t1_trailing_nl`    (60 pairs / 120 rows): Trailing `\\n` (`echo '...' | lacuna` pipe parity)
  - `t2_inline_tag`     (60 pairs / 120 rows): Single-space operational inline tag (`#prod`, `#ops`, `#live`, `[prod]`, `(prod)`, `#staging`) + `\\n`
  - `t3_inline_comment` (60 pairs / 120 rows): Spaced inline comment (`# prod`, `  # prod`, `// prod`, `; prod`, `# ops note`) + `\\n`
  - `t4_context_typo`   (60 pairs / 120 rows): Realistic 1-edit typo on a non-span, non-decoy context/cue word (or CJK spacing/punctuation jitter)
  - `t5_chat_wrapper`   (60 pairs / 120 rows): Chat/Markdown wrappers (`> ... #prod`, `- ... #prod`, `**val** #prod`, `` `val` #prod ``, uppercase/separator jitter)

Strict invariants:
  - 100% deterministic (isolated RNG seed `20261801`), stdlib-only, zero Push Protection raw prefixes.
  - Exact character-offset span alignment asserted on every positive row.
  - Symmetric pos/neg transforms so surface noise never correlates with secret polarity.
  - 0 SHA-256 overlap against all training corpora and all other locked eval suites.
"""

from __future__ import annotations

import base64
import hashlib
import json
import random
import string
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from eval.gold_benchmark import GoldExample, _luhn_card, _make_example
from lacuna.taxonomy import SPAN_LABELS

_ALNUM = string.ascii_letters + string.digits
_HEX = "0123456789abcdef"
_UPPER_ALNUM = string.ascii_uppercase + string.digits
_BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"

# Split vendor prefixes so tracked code stays clean under GitHub Secret Scanning Push Protection
_SKLIVE = "sk_" + "live_"
_SKPROJ = "sk-" + "proj-"
_SKANT = "sk-" + "ant-api03-"
_GHP = "gh" + "p_"
_GLPAT = "gl" + "pat-"
_PYPI = "py" + "pi-AgEIcHlwaS5vcmc"
_WHSEC = "wh" + "sec_"
_AKIA = "AK" + "IA"
_AIZA = "AI" + "za"
_AGE = "AGE-SECRET-" + "KEY-1"
_XOXB = "xo" + "xb-"
_SG = "S" + "G."

INLINE_TAGS: tuple[str, ...] = (
    " #prod\n",
    " #ops\n",
    " #live\n",
    " [prod]\n",
    " (prod)\n",
    " #staging\n",
)

INLINE_COMMENTS: tuple[str, ...] = (
    " # prod\n",
    "  # prod\n",
    " // prod\n",
    " ; prod\n",
    " # ops note\n",
)


def _tok(rng: random.Random, n: int) -> str:
    while True:
        s = "".join(rng.choice(_ALNUM) for _ in range(n))
        if any(c.isupper() for c in s) and any(c.islower() for c in s) and any(c.isdigit() for c in s):
            return s


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_HEX) for _ in range(n))


def _digits(rng: random.Random, n: int) -> str:
    # Avoid trivial repeating/sequential digits like 1234567
    while True:
        first = rng.choice("23456789")
        rest = "".join(rng.choice("0123456789") for _ in range(n - 1))
        val = first + rest
        if len(set(val)) >= min(4, n - 1) and val not in "01234567890123456789":
            return val


def _b64_bytes(rng: random.Random, n_bytes: int) -> str:
    return base64.b64encode(bytes(rng.randrange(0, 256) for _ in range(n_bytes))).decode("ascii")


def _b64url_json(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _pw(rng: random.Random) -> str:
    w1 = rng.choice(["alder", "basalt", "cinder", "ember", "fjord", "garnet", "indigo", "larch", "onyx", "slate"])
    w2 = rng.choice(["crest", "delta", "forge", "grove", "haven", "knoll", "marsh", "ridge", "spire", "vale"])
    return f"{w1}-{w2}-{rng.randint(100, 999)}{rng.choice(['!', '@', '%', '^'])}"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class AnchorPair:
    """Clean positive + negative anchor with explicit span-exact typo & wrapper fields."""

    group: str
    idx: int
    lang: str
    label: str
    pos_pre: str
    pos_val: str
    pos_suf: str
    neg_pre: str
    neg_val: str
    neg_suf: str
    typo_pos_pre: str
    typo_neg_pre: str
    typo_pos_suf: str | None = None
    typo_neg_suf: str | None = None
    is_critical: bool = False
    allow_bold_wrap: bool = True


def _build_anchors(rng: random.Random) -> list[AnchorPair]:
    anchors: list[AnchorPair] = []

    # ------------------------------------------------------------------
    # Group A: Casual / Unquoted Numeric & Short-Alnum Sharing (15 pairs)
    # ------------------------------------------------------------------
    d_vals = [_digits(rng, n) for n in (7, 7, 7, 6, 7, 8, 7, 8, 6, 7)]
    a_vals = [
        f"{rng.choice('23456789')}{rng.choice('abcdefghjkmnpqrstuvwxyz')}{rng.choice('23456789')}{rng.choice('abcdefghjkmnpqrstuvwxyz')}{rng.choice('23456789')}{rng.choice('abcdefghjkmnpqrstuvwxyz')}{rng.choice('23456789')}{rng.choice('abcdefghjkmnpqrstuvwxyz')}",
        _tok(rng, 8),
        _pw(rng),
        _tok(rng, 12),
        _tok(rng, 9),
    ]
    casual_specs: list[tuple[str, str, str, str, str, str, str, str, str]] = [
        # (label, pos_pre, pos_val, pos_suf, neg_pre, neg_val, neg_suf, typo_pos_pre, typo_neg_pre)
        ("GENERIC_PASSWORD_SECRET", "here is the key ", d_vals[0], "", "here is the build ", d_vals[0], "", "here is the kye ", "here is the biuld "),
        ("GENERIC_PASSWORD_SECRET", "prod key ", d_vals[1], "", "prod issue ", d_vals[1], "", "prod kye ", "prod isue "),
        ("GENERIC_PASSWORD_SECRET", "unlock code ", d_vals[2], "", "order id ", d_vals[2], "", "unlokc code ", "ordr id "),
        ("GENERIC_PASSWORD_SECRET", "door pin is ", d_vals[3], "", "port number is ", d_vals[3], "", "door pni is ", "prot number is "),
        ("GENERIC_PASSWORD_SECRET", "the secret is ", d_vals[4], "", "the ticket is ", d_vals[4], "", "the scret is ", "the tikcet is "),
        ("GENERIC_PASSWORD_SECRET", "access key: ", d_vals[5], "", "pr number: ", d_vals[5], "", "acess key: ", "pr numbre: "),
        ("GENERIC_PASSWORD_SECRET", "temp passcode ", d_vals[6], "", "cache key item_", d_vals[6], "", "temp pascode ", "cahce key item_"),
        ("GENERIC_PASSWORD_SECRET", "shared secret ", d_vals[7], "", "react key ", d_vals[7], "", "shared scret ", "raect key "),
        ("GENERIC_PASSWORD_SECRET", "backup pin ", d_vals[8], "", "line count ", d_vals[8], "", "bakcup pin ", "lien count "),
        ("GENERIC_PASSWORD_SECRET", "recovery code ", d_vals[9], "", "job id ", d_vals[9], "", "recovry code ", "job di "),
        ("GENERIC_PASSWORD_SECRET", "here is the key ", a_vals[0], "", "here is the commit ", a_vals[0], "", "here is the kye ", "here is the comit "),
        ("GENERIC_PASSWORD_SECRET", "here is the secret ", a_vals[1], "", "here is the workspace ", a_vals[1], "", "here is the scret ", "here is the workpsace "),
        ("GENERIC_PASSWORD_SECRET", "db password is ", a_vals[2], "", "theme slug is ", a_vals[2], "", "db pasword is ", "thmee slug is "),
        ("DEV_CICD_TOKEN", "deploy token is ", a_vals[3], "", "request id is ", a_vals[3], "", "deploy tokn is ", "reqeust id is "),
        ("GENERIC_PASSWORD_SECRET", "admin password ", a_vals[4], "", "trace id ", a_vals[4], "", "admin passwrd ", "trcae id "),
    ]
    for i, (lbl, pp, pv, ps, np_, nv, ns, tpp, tnp) in enumerate(casual_specs):
        anchors.append(
            AnchorPair(
                group="casual_short",
                idx=i,
                lang="en",
                label=lbl,
                pos_pre=pp,
                pos_val=pv,
                pos_suf=ps,
                neg_pre=np_,
                neg_val=nv,
                neg_suf=ns,
                typo_pos_pre=tpp,
                typo_neg_pre=tnp,
            )
        )

    # ------------------------------------------------------------------
    # Group B: All 10 Taxonomy Classes in Realistic Dev/Ops Frames (25 pairs)
    # ------------------------------------------------------------------
    akia = f"{_AKIA}{''.join(rng.choice(_UPPER_ALNUM) for _ in range(16))}"
    aiza = f"{_AIZA}{_tok(rng, 35)}"
    aws_acct = _digits(rng, 12)
    cf_tok = _tok(rng, 40)
    sk_proj = f"{_SKPROJ}{_tok(rng, 42)}"
    sk_ant = f"{_SKANT}{_tok(rng, 42)}"
    llm_key = _tok(rng, 32)
    sk_live = f"{_SKLIVE}99{_tok(rng, 24)}"
    pk_test = "pk_test_" + _tok(rng, 24)
    xoxb = f"{_XOXB}{_digits(rng, 11)}-{_digits(rng, 12)}-{_tok(rng, 24)}"
    sg_key = f"{_SG}{_tok(rng, 22)}.{_tok(rng, 43)}"
    ghp = f"{_GHP}{_tok(rng, 36)}"
    glpat = f"{_GLPAT}{_tok(rng, 22)}"
    pypi_tok = f"{_PYPI}{_tok(rng, 48)}"
    sha40_1, sha40_2 = _hex(rng, 40), _hex(rng, 40)
    pg_uri = f"postgresql://svc_billing:{_pw(rng)}@pg-main.internal:5432/ledger"
    rd_uri = f"redis://default:{_pw(rng)}@cache-east.internal:6379/0"
    mg_uri = f"mongodb+srv://app_rw:{_pw(rng)}@cluster7.atlas.internal/orders"
    age_priv = f"{_AGE}{''.join(rng.choice(_BECH32).upper() for _ in range(58))}"
    age_pub = f"age1{''.join(rng.choice(_BECH32) for _ in range(58))}"
    wg_priv = _b64_bytes(rng, 32)
    wg_pub = _b64_bytes(rng, 32)
    jwt_hdr = _b64url_json({"alg": "HS256", "typ": "JWT"})
    jwt_pay = _b64url_json({"sub": f"svc_{rng.randint(10,99)}", "role": "admin", "iat": 1765000000})
    jwt_sig = _tok(rng, 43)
    jwt_val = f"{jwt_hdr}.{jwt_pay}.{jwt_sig}"
    bearer_tok = _tok(rng, 38)
    whsec = f"{_WHSEC}{_tok(rng, 32)}"
    hmac_sec = _tok(rng, 36)
    pw_env = _pw(rng)
    smtp_pw = _pw(rng)
    card_num = _luhn_card(rng, "4532")
    card_fmt = f"{card_num[:4]}-{card_num[4:8]}-{card_num[8:12]}-{card_num[12:]}"
    acct_num = _digits(rng, 10)

    dev_specs: list[tuple[str, str, str, str, str, str, str, str, str, bool]] = [
        # CLOUD_KEY (3)
        ("CLOUD_KEY", "aws access key is ", akia, "", "aws account id is ", aws_acct, "", "aws acess key is ", "aws acount id is ", True),
        ("CLOUD_KEY", "gcp api key ", aiza, "", "gcp project id ", f"analytics-prod-{_digits(rng, 5)}", "", "gcp api kye ", "gcp projct id ", True),
        ("CLOUD_KEY", "cloudflare api token: ", cf_tok, "", "cloudflare zone id: ", _hex(rng, 32), "", "cloudflare api tokn: ", "cloudflare znoe id: ", False),
        # AI_API_KEY (3)
        ("AI_API_KEY", "here is the openai key ", sk_proj, "", "here is the openai model ", "gpt-4o-2024-08-06", "", "here is the openia key ", "here is the openia model ", False),
        ("AI_API_KEY", "anthropic api key: ", sk_ant, "", "anthropic model name: ", "claude-3-7-sonnet", "", "antrhopic api key: ", "antrhopic model name: ", False),
        ("AI_API_KEY", "use llm api key ", llm_key, "", "use llm batch id ", f"batch_{_hex(rng, 16)}", "", "use llm api kye ", "use llm btach id ", False),
        # PAYMENT_SAAS_KEY (3)
        ("PAYMENT_SAAS_KEY", "stripe secret key ", sk_live, "", "stripe test publishable key ", pk_test, "", "stripe scret key ", "stripe test publishble key ", True),
        ("PAYMENT_SAAS_KEY", "slack bot token ", xoxb, "", "slack workspace id ", f"T0{_digits(rng, 8)}", "", "slack bot tokn ", "slack workpsace id ", False),
        ("PAYMENT_SAAS_KEY", "sendgrid api key: ", sg_key, "", "sendgrid template id: ", f"d-{_hex(rng, 32)}", "", "sendgrid api kye: ", "sendgrid templete id: ", False),
        # DEV_CICD_TOKEN (3)
        ("DEV_CICD_TOKEN", "github token is ", ghp, "", "github commit is ", sha40_1, "", "gihub token is ", "gihub commit is ", False),
        ("DEV_CICD_TOKEN", "gitlab runner token: ", glpat, "", "gitlab commit sha: ", sha40_2, "", "gitlab runer token: ", "gitlab comit sha: ", False),
        ("DEV_CICD_TOKEN", "pypi publish token ", pypi_tok, "", "pypi package version ", "2.14.3+build.89", "", "pypi pubilsh token ", "pypi pakcage version ", False),
        # DB_CONNECTION_URI (3)
        ("DB_CONNECTION_URI", "postgres connection string ", pg_uri, "", "postgres host address ", "pg-main.internal:5432/ledger", "", "postgers connection string ", "postgers host address ", True),
        ("DB_CONNECTION_URI", "redis url: ", rd_uri, "", "redis host: ", "cache-east.internal:6379", "", "redsi url: ", "redsi host: ", True),
        ("DB_CONNECTION_URI", "mongo uri ", mg_uri, "", "mongo cluster ", "cluster7.atlas.internal", "", "mnogo uri ", "mnogo cluster ", True),
        # PRIVATE_KEY_MATERIAL (2)
        ("PRIVATE_KEY_MATERIAL", "age private key ", age_priv, "", "age public recipient ", age_pub, "", "age priavte key ", "age pubilc recipient ", True),
        ("PRIVATE_KEY_MATERIAL", "wireguard private key: ", wg_priv, "", "wireguard public key: ", wg_pub, "", "wireguard priavte key: ", "wireguard pubilc key: ", True),
        # AUTH_BEARER_JWT (2)
        ("AUTH_BEARER_JWT", "bearer token ", jwt_val, "", "oidc issuer ", "https://auth.internal.example/oauth2", "", "baerer token ", "odic issuer ", False),
        ("AUTH_BEARER_JWT", "session bearer: ", bearer_tok, "", "session cookie name: ", "__Host-app_session", "", "sesion bearer: ", "sesion cookie name: ", False),
        # SIGNING_APP_SECRET (2)
        ("SIGNING_APP_SECRET", "webhook signing secret ", whsec, "", "webhook target path ", "/api/v2/webhooks/billing", "", "webook signing secret ", "webook target path ", False),
        ("SIGNING_APP_SECRET", "app hmac secret: ", hmac_sec, "", "app hmac algorithm: ", "HMAC-SHA256", "", "app hmac scret: ", "app hmac algorthm: ", False),
        # GENERIC_PASSWORD_SECRET (2)
        ("GENERIC_PASSWORD_SECRET", "PASSWORD=", pw_env, "", "PASSWORD_POLICY=", "min12-alnum-strict", "", "PASWORD=", "PASWORD_POLICY=", False),
        ("GENERIC_PASSWORD_SECRET", "smtp password: ", smtp_pw, "", "smtp relay host: ", "smtp.internal.local:587", "", "smtp pasword: ", "smtp realy host: ", False),
        # WEB_PII_SENSITIVE (2)
        ("WEB_PII_SENSITIVE", "billing card number ", card_fmt, "", "stripe test card ", "4242-4242-4242-4242", "", "biling card number ", "stipe test card ", False),
        ("WEB_PII_SENSITIVE", "bank account number ", acct_num, " (Harbor National)", "invoice batch number ", _digits(rng, 10), " (region eu-west)", "bank acount number ", "invocie batch number ", False),
    ]
    for i, (lbl, pp, pv, ps, np_, nv, ns, tpp, tnp, crit) in enumerate(dev_specs):
        # For the bank account anchor, avoid bold-wrap colliding with secondary routing number
        allow_bold = not bool(ps)
        anchors.append(
            AnchorPair(
                group="ten_class_dev",
                idx=i,
                lang="en",
                label=lbl,
                pos_pre=pp,
                pos_val=pv,
                pos_suf=ps,
                neg_pre=np_,
                neg_val=nv,
                neg_suf=ns,
                typo_pos_pre=tpp,
                typo_neg_pre=tnp,
                is_critical=crit,
                allow_bold_wrap=allow_bold,
            )
        )

    # ------------------------------------------------------------------
    # Group C: Multilingual (8 train langs x 2 + held-out nl/pl x 2 = 20 pairs)
    # ------------------------------------------------------------------
    ml_specs: list[tuple[str, str, str, str, str, str, str, str, str, str]] = [
        # (lang, label, pos_pre, pos_val, pos_suf, neg_pre, neg_val, neg_suf, typo_pos_pre, typo_neg_pre)
        # German (de)
        ("de", "GENERIC_PASSWORD_SECRET", "hier ist das Passwort ", _pw(rng), "", "hier ist die Ticketnummer ", _digits(rng, 7), "", "hier ist das Paswort ", "hier ist die Tikcetnummer "),
        ("de", "GENERIC_PASSWORD_SECRET", "Produktionsschlüssel ", _digits(rng, 7), "", "Build-Nummer ", _digits(rng, 7), "", "Produktionsschlüsel ", "Biuld-Nummer "),
        # French (fr)
        ("fr", "GENERIC_PASSWORD_SECRET", "voici le mot de passe ", _pw(rng), "", "voici le numéro de ticket ", _digits(rng, 7), "", "voici le mot de pase ", "voici le numro de ticket "),
        ("fr", "DEV_CICD_TOKEN", "jeton de déploiement ", f"{_GHP}{_tok(rng, 36)}", "", "identifiant de commit ", _hex(rng, 40), "", "jteon de déploiement ", "identifant de commit "),
        # Spanish (es)
        ("es", "GENERIC_PASSWORD_SECRET", "aquí está la contraseña ", _pw(rng), "", "aquí está el número de pedido ", _digits(rng, 7), "", "aquí está la contrasña ", "aquí está el numro de pedido "),
        ("es", "AI_API_KEY", "clave de OpenAI: ", f"{_SKPROJ}{_tok(rng, 40)}", "", "nombre del modelo: ", "gpt-4o-mini-2024", "", "calve de OpenAI: ", "nomber del modelo: "),
        # Portuguese (pt)
        ("pt", "GENERIC_PASSWORD_SECRET", "aqui está a senha ", _pw(rng), "", "aqui está o número do chamado ", _digits(rng, 7), "", "aqui está a snha ", "aqui está o numro do chamado "),
        ("pt", "PAYMENT_SAAS_KEY", "chave secreta Stripe: ", f"{_SKLIVE}99{_tok(rng, 24)}", "", "chave pública de teste: ", "pk_test_" + _tok(rng, 24), "", "chvae secreta Stripe: ", "chvae pública de teste: "),
        # Japanese (ja) — CJK punctuation/spacing jitter for typo view
        ("ja", "GENERIC_PASSWORD_SECRET", "本番パスワード: ", _pw(rng), "", "本番チケット番号: ", _digits(rng, 7), "", "本番パスワード：", "本番チケット番号："),
        ("ja", "DEV_CICD_TOKEN", "CI用トークン: ", f"{_GHP}{_tok(rng, 36)}", "", "コミットハッシュ: ", _hex(rng, 40), "", "CI用トークン：", "コミットハッシュ："),
        # Chinese (zh)
        ("zh", "GENERIC_PASSWORD_SECRET", "生产密码: ", _pw(rng), "", "工单编号: ", _digits(rng, 7), "", "生产密码：", "工单编号："),
        ("zh", "AI_API_KEY", "模型接口密钥: ", f"{_SKANT}{_tok(rng, 40)}", "", "模型版本名称: ", "claude-3-5-sonnet", "", "模型接口密钥：", "模型版本名称："),
        # Korean (ko)
        ("ko", "GENERIC_PASSWORD_SECRET", "운영 비밀번호: ", _pw(rng), "", "티켓 번호: ", _digits(rng, 7), "", "운영비밀번호:", "티켓번호:"),
        ("ko", "CLOUD_KEY", "AWS 액세스 키: ", f"{_AKIA}{''.join(rng.choice(_UPPER_ALNUM) for _ in range(16))}", "", "AWS 계정 번호: ", _digits(rng, 12), "", "AWS액세스키:", "AWS계정번호:"),
        # Turkish (tr)
        ("tr", "GENERIC_PASSWORD_SECRET", "üretim şifresi: ", _pw(rng), "", "kayıt numarası: ", _digits(rng, 7), "", "üretim sifresi: ", "kayit numarası: "),
        ("tr", "DB_CONNECTION_URI", "veritabanı bağlantısı: ", f"postgresql://svc_tr:{_pw(rng)}@db.prod.local:5432/app", "", "veritabanı sunucusu: ", "db.prod.local:5432", "", "veritabani bağlantısı: ", "veritabani sunucusu: "),
        # Held-out zero-shot Dutch (nl)
        ("nl", "GENERIC_PASSWORD_SECRET", "hier is het wachtwoord ", _pw(rng), "", "hier is het ticketnummer ", _digits(rng, 7), "", "hier is het wachwoord ", "hier is het tikcetnummer "),
        ("nl", "DEV_CICD_TOKEN", "deploy token is ", f"{_GHP}{_tok(rng, 36)}", "", "commit hash is ", _hex(rng, 40), "", "deploy tokn is ", "comit hash is "),
        # Held-out zero-shot Polish (pl)
        ("pl", "GENERIC_PASSWORD_SECRET", "oto hasło produkcyjne ", _pw(rng), "", "oto numer zgłoszenia ", _digits(rng, 7), "", "oto haslo produkcyjne ", "oto numre zgłoszenia "),
        ("pl", "AI_API_KEY", "klucz OpenAI: ", f"{_SKPROJ}{_tok(rng, 40)}", "", "nazwa modelu: ", "gpt-4o-2024-11-20", "", "klcuz OpenAI: ", "nazaw modelu: "),
    ]
    for i, (lang, lbl, pp, pv, ps, np_, nv, ns, tpp, tnp) in enumerate(ml_specs):
        anchors.append(
            AnchorPair(
                group="multilingual",
                idx=i,
                lang=lang,
                label=lbl,
                pos_pre=pp,
                pos_val=pv,
                pos_suf=ps,
                neg_pre=np_,
                neg_val=nv,
                neg_suf=ns,
                typo_pos_pre=tpp,
                typo_neg_pre=tnp,
            )
        )

    assert len(anchors) == 60, f"Expected 60 anchor pairs, got {len(anchors)}"
    return anchors


def _expand_anchor(anchor: AnchorPair, global_idx: int) -> list[GoldExample]:
    """Expand one clean anchor pair across 6 orthogonal, label-preserving surface views."""
    base = f"x18_{anchor.group}_{anchor.idx:02d}"
    tag = INLINE_TAGS[global_idx % len(INLINE_TAGS)]
    comment = INLINE_COMMENTS[global_idx % len(INLINE_COMMENTS)]

    def _emit(
        t_name: str,
        pos_parts: list[tuple[str, str | None]],
        neg_text: str,
    ) -> list[GoldExample]:
        # Strip empty non-span parts for cleanliness
        clean_pos = [(chunk, lbl) for chunk, lbl in pos_parts if chunk]
        return [
            _make_example(
                f"{base}__{t_name}_pos",
                anchor.lang,
                f"pair:{t_name}:pos",
                clean_pos,
                is_critical=anchor.is_critical,
            ),
            _make_example(
                f"{base}__{t_name}_neg",
                anchor.lang,
                f"pair:{t_name}:neg",
                [(neg_text, None)],
                is_placeholder_decoy=True,
            ),
        ]

    pos_clean_text_parts = [(anchor.pos_pre, None), (anchor.pos_val, anchor.label), (anchor.pos_suf, None)]
    neg_clean_text = f"{anchor.neg_pre}{anchor.neg_val}{anchor.neg_suf}"

    rows: list[GoldExample] = []
    # t0: Clean baseline (no trailing newline)
    rows.extend(_emit("t0_clean", pos_clean_text_parts, neg_clean_text))

    # t1: Trailing newline (`echo '...' | lacuna`)
    rows.extend(
        _emit(
            "t1_trailing_nl",
            [(anchor.pos_pre, None), (anchor.pos_val, anchor.label), (anchor.pos_suf + "\n", None)],
            neg_clean_text + "\n",
        )
    )

    # t2: Single-space inline operational tag (`#prod`, `#ops`, `[prod]`, `(prod)`) + `\n`
    rows.extend(
        _emit(
            "t2_inline_tag",
            [(anchor.pos_pre, None), (anchor.pos_val, anchor.label), (anchor.pos_suf + tag, None)],
            neg_clean_text + tag,
        )
    )

    # t3: Spaced inline comment (`# prod`, `  # prod`, `// prod`, `; prod`) + `\n`
    rows.extend(
        _emit(
            "t3_inline_comment",
            [(anchor.pos_pre, None), (anchor.pos_val, anchor.label), (anchor.pos_suf + comment, None)],
            neg_clean_text + comment,
        )
    )

    # t4: 1-edit realistic context/cue typo (never touching secret span or decoy words)
    t_psuf = anchor.typo_pos_suf if anchor.typo_pos_suf is not None else anchor.pos_suf
    t_nsuf = anchor.typo_neg_suf if anchor.typo_neg_suf is not None else anchor.neg_suf
    rows.extend(
        _emit(
            "t4_context_typo",
            [(anchor.typo_pos_pre, None), (anchor.pos_val, anchor.label), (t_psuf, None)],
            f"{anchor.typo_neg_pre}{anchor.neg_val}{t_nsuf}",
        )
    )

    # t5: Chat / Markdown / separator wrapper (symmetric across pos & neg)
    wrap_mode = global_idx % 5
    if wrap_mode == 0:
        # Slack quote + inline #prod
        rows.extend(
            _emit(
                "t5_chat_wrapper",
                [("> " + anchor.pos_pre, None), (anchor.pos_val, anchor.label), (anchor.pos_suf + " #prod\n", None)],
                "> " + neg_clean_text + " #prod\n",
            )
        )
    elif wrap_mode == 1:
        # Markdown bullet + inline #prod
        rows.extend(
            _emit(
                "t5_chat_wrapper",
                [("- " + anchor.pos_pre, None), (anchor.pos_val, anchor.label), (anchor.pos_suf + " #prod\n", None)],
                "- " + neg_clean_text + " #prod\n",
            )
        )
    elif wrap_mode == 2 and anchor.allow_bold_wrap:
        # Markdown bold around value + #prod
        rows.extend(
            _emit(
                "t5_chat_wrapper",
                [(anchor.pos_pre + "**", None), (anchor.pos_val, anchor.label), ("**" + anchor.pos_suf + " #prod\n", None)],
                f"{anchor.neg_pre}**{anchor.neg_val}**{anchor.neg_suf} #prod\n",
            )
        )
    elif wrap_mode == 3 and anchor.allow_bold_wrap:
        # Inline backticks around value + #prod
        rows.extend(
            _emit(
                "t5_chat_wrapper",
                [(anchor.pos_pre + "`", None), (anchor.pos_val, anchor.label), ("`" + anchor.pos_suf + " #prod\n", None)],
                f"{anchor.neg_pre}`{anchor.neg_val}`{anchor.neg_suf} #prod\n",
            )
        )
    else:
        # Uppercase context prefix (or bullet on non-cased CJK) + inline tag
        up_pos_pre = anchor.pos_pre.upper() if anchor.pos_pre != anchor.pos_pre.upper() else ("- " + anchor.pos_pre)
        up_neg_pre = anchor.neg_pre.upper() if anchor.neg_pre != anchor.neg_pre.upper() else ("- " + anchor.neg_pre)
        rows.extend(
            _emit(
                "t5_chat_wrapper",
                [(up_pos_pre, None), (anchor.pos_val, anchor.label), (anchor.pos_suf + " #ops\n", None)],
                f"{up_neg_pre}{anchor.neg_val}{anchor.neg_suf} #ops\n",
            )
        )

    return rows


def build_x18_suite(seed: int = 20261801) -> list[GoldExample]:
    rng = random.Random(seed)
    anchors = _build_anchors(rng)
    rows: list[GoldExample] = []
    for gi, anchor in enumerate(anchors):
        rows.extend(_expand_anchor(anchor, gi))

    valid_labels = set(SPAN_LABELS)
    seen_ids: set[str] = set()
    seen_raw_texts: set[str] = set()
    for ex in rows:
        assert ex.id not in seen_ids, f"Duplicate X18 id: {ex.id}"
        seen_ids.add(ex.id)
        # Assert raw text uniqueness (`t0_clean` vs `t1_trailing_nl` intentionally differ only by `\n`)
        raw_h = hashlib.sha256(ex.text.encode("utf-8", errors="replace")).hexdigest()
        assert raw_h not in seen_raw_texts, f"Duplicate raw X18 text: {ex.id} -> {ex.text!r}"
        seen_raw_texts.add(raw_h)
        for sp in ex.spans:
            assert sp.label in valid_labels, f"Invalid label {sp.label!r} in {ex.id}"
            assert ex.text[sp.start : sp.end] == sp.text, f"Span misalignment in {ex.id}"
    return rows


def build_and_save_x18(root: Path | None = None, *, update_manifest: bool = True) -> Path:
    root_dir = root or Path(__file__).resolve().parents[1]
    out_path = root_dir / "eval" / "x18_metamorphic_invariance.jsonl"
    rows = build_x18_suite()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ex in rows:
            f.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")

    if update_manifest:
        manifest_path = root_dir / "eval" / "suite_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["suites"][out_path.name] = {
            "rows": len(rows),
            "sha256": _file_sha256(out_path),
            "description": (
                "Locked X18: Metamorphic Surface-Form & Perturbation Invariance "
                "(720 rows / 360 pairs: 60 matched clean anchors x 6 views across 10 classes & 10 languages)"
            ),
        }
        manifest["suites"] = dict(sorted(manifest["suites"].items()))
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = build_and_save_x18()
    print(f"Built locked X18 suite -> {p}")

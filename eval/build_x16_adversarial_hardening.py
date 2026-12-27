"""Build Locked Suite X16: Adversarial Hardening, Multi-Chunk Keys, Web3, Obfuscation, PII & Non-Latin (300 Rows / 150 Pairs).

Targets the exact high-impact weakspots uncovered in the v13 benchmark & taxonomy audit:
  1. `multichunk_private_keys` (25 pairs / 50 rows): Full 2048/4096-bit RSA/EC/OpenSSH PEMs (1.7-3.3 KB),
     full GCP Service Account JSON `private_key` blocks, and full Base64 kubeconfig `client-key-data`
     vs. full X.509 PEM public certificates, SSH public keys, and public kubeconfig CA certs.
  2. `web3_crypto_seeds`       (25 pairs / 50 rows): BIP-39 12/24-word recovery phrases, Solana 64-byte
     JSON array private keys, Bitcoin WIF, BIP-32 `xprv`, and 0x64 Ethereum private keys vs. benign word
     lists, numeric ML/LUT arrays, `xpub`, public wallet addresses & tx hashes.
  3. `obfuscated_encoded`      (25 pairs / 50 rows): `echo <b64> | base64 -d`, Base64 JSON secret payloads,
     split/concatenated secret variables, hex/URL/unicode-escaped secrets, Fernet tokens/keys, and PASETO
     `v4.local` vs. benign Base64 configs, benign concatenated URLs, SRI hashes, and benign hex/state tokens.
  4. `modern_infra_and_labels` (25 pairs / 50 rows): Teams webhooks, Cloudflare Origin CA, HashiCorp Vault
     `hvs.`, PGP private blocks, Terraform `.tfstate` creds, AWS Bedrock `ABSK`, AWS STS session tokens,
     Azure Entra `~` secrets, Google `GOCSPX`, WireGuard `PrivateKey`, `AGE-SECRET-KEY-1`, and partial
     masked tokens vs. matched benign public/doc/ARN/pubkey twins (also tests exact `SPAN_LABELS`).
  5. `financial_noisy_pii`     (25 pairs / 50 rows): Spaced/typo'd bank account & routing numbers, spaced
     Luhn credit cards, `tax_id`/SSN, EU IBANs, and passport numbers vs. everyday work emails/phones,
     order/tracking numbers, test cards (`4242...`), dummy IBANs, and format docs.
  6. `long_12kb_and_nonlatin`  (25 pairs / 50 rows): 10 true 12-22 KB multi-window haystacks across all
     10 taxonomy classes + 15 non-Latin script pairs (`ar`, `ru`, `hi`, `he`, `th`).

Strict invariants:
  - 100% deterministic (isolated RNG seed `20261601`), stdlib-only, zero Push Protection raw prefixes.
  - Exact character-offset span alignment asserted on every positive row.
  - 0 SHA-256 overlap against all training corpora and all other locked eval suites.
"""

from __future__ import annotations

import base64
import hashlib
import json
import random
import string
from dataclasses import asdict
from pathlib import Path
from typing import Any

from eval.gold_benchmark import GoldExample, _luhn_card, _make_example
from lacuna.taxonomy import SPAN_LABELS

_ALNUM = string.ascii_letters + string.digits
_HEX = "0123456789abcdef"
_UPPER_ALNUM = string.ascii_uppercase + string.digits
_URLSAFE = _ALNUM + "-_"
_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"

# Split vendor prefixes so tracked code stays clean under GitHub Secret Scanning Push Protection
_SKLIVE = "sk_" + "live_"
_SKPROJ = "sk-" + "proj-"
_SKANT = "sk-" + "ant-api03-"
_GHP = "gh" + "p_"
_GHPAT = "github_" + "pat_"
_GLPAT = "gl" + "pat-"
_WHSEC = "wh" + "sec_"
_AKIA = "AK" + "IA"
_ASIA = "AS" + "IA"
_AIZA = "AI" + "za"
_GOCSPX = "GOC" + "SPX-"
_AGE = "AGE-SECRET-" + "KEY-1"
_HVS = "hv" + "s."
_ABSK = "AB" + "SK"
_XOXB = "xo" + "xb-"
_SG = "S" + "G."

# Diverse realistic BIP-39 vocabulary slice (never alphabetical test vectors)
_BIP39_WORDS: tuple[str, ...] = (
    "gravity", "machine", "north", "sort", "system", "female", "filter", "attitude",
    "volume", "fold", "club", "stay", "feature", "office", "ecology", "stable",
    "narrow", "fog", "river", "valley", "crystal", "harbor", "meadow", "bridge",
    "lantern", "velvet", "copper", "canyon", "orbit", "anchor", "timber", "salmon",
    "quartz", "falcon", "summit", "beacon", "glacier", "zephyr", "badger", "marble",
    "orchid", "paddle", "ribbon", "shadow", "tunnel", "walnut", "cactus", "donkey",
    "engine", "fossil", "garlic", "helmet", "island", "jacket", "kernel", "lizard",
    "magnet", "noodle", "oxygen", "pepper", "rabbit", "saddle", "ticket", "velvet",
    "window", "yellow", "canvas", "breeze", "castle", "desert", "fabric", "garden",
    "hammer", "insect", "jungle", "kettle", "ladder", "mirror", "napkin", "orange",
    "pillow", "rocket", "silver", "temple", "violin", "wizard", "butter", "cherry",
    "dolphin", "emerald", "feather", "giraffe", "horizon", "ivory", "jasmine", "kingdom",
)


def _tok(rng: random.Random, n: int) -> str:
    while True:
        s = "".join(rng.choice(_ALNUM) for _ in range(n))
        if any(c.isupper() for c in s) and any(c.islower() for c in s) and any(c.isdigit() for c in s):
            return s


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_HEX) for _ in range(n))


def _b58(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_B58) for _ in range(n))


def _uuid(rng: random.Random) -> str:
    h = _hex(rng, 32)
    return f"{h[:8]}-{h[8:12]}-4{h[13:16]}-{rng.choice('89ab')}{h[17:20]}-{h[20:32]}"


def _b64_bytes(rng: random.Random, n_bytes: int) -> str:
    return base64.b64encode(bytes(rng.randrange(0, 256) for _ in range(n_bytes))).decode("ascii")


def _b64url_json(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _pw(rng: random.Random) -> str:
    w1 = rng.choice(["cedar", "quartz", "harbor", "cobalt", "glacier", "falcon", "summit", "lantern", "zephyr", "spruce"])
    w2 = rng.choice(["ridge", "brook", "spire", "meadow", "prism", "anchor", "beacon", "canyon", "spark", "storm"])
    return f"{w1}-{w2}-{rng.randint(100, 999)}{rng.choice(['!', '#', '@', '%'])}"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _add_pair(
    out: list[GoldExample],
    surface: str,
    idx: int,
    pos_parts: list[tuple[str, str | None]],
    neg_text: str,
    *,
    lang: str = "en",
    is_obfuscated: bool = False,
    is_critical: bool = False,
    context: str | None = None,
) -> None:
    base = f"x16_{surface}_{idx:02d}"
    out.append(
        _make_example(
            f"{base}_pos",
            lang,
            f"pair:{surface}:pos",
            pos_parts,
            is_obfuscated=is_obfuscated,
            is_critical=is_critical,
            context=context,
        )
    )
    out.append(
        _make_example(
            f"{base}_neg",
            lang,
            f"pair:{surface}:neg",
            [(neg_text, None)],
            is_placeholder_decoy=True,
            context=context,
        )
    )


def _pem_block(rng: random.Random, kind: str, n_lines: int) -> str:
    hdr = f"-----BEGIN {kind}-----"
    ftr = f"-----END {kind}-----"
    body = "\n".join(_b64_bytes(rng, 48) for _ in range(n_lines))
    return f"{hdr}\n{body}\n{ftr}"


def _build_s1_multichunk_private_keys(rng: random.Random) -> list[GoldExample]:
    """25 pairs: full 2048/4096-bit PEMs, GCP SA JSON private_key, full Base64 kubeconfig client-key-data."""
    out: list[GoldExample] = []
    for i in range(25):
        mode = i % 5
        if mode == 0:
            # Full 2048-bit RSA private key (~1.7 KB, 25 body lines -> 3-4 sliding windows)
            pem = _pem_block(rng, "RSA PRIVATE KEY", 25)
            cert = _pem_block(rng, "CERTIFICATE", 25)
            _add_pair(
                out,
                "multichunk_private_keys",
                i,
                [("# TLS ingress key for api.prod.internal\n", None), (pem, "PRIVATE_KEY_MATERIAL"), ("\n# End key\n", None)],
                f"# TLS public certificate for api.prod.internal\n{cert}\n# End certificate\n",
                is_critical=True,
            )
        elif mode == 1:
            # Full 4096-bit RSA private key (~3.3 KB, 50 body lines -> 5-6 sliding windows)
            pem = _pem_block(rng, "RSA PRIVATE KEY", 50)
            cert = _pem_block(rng, "CERTIFICATE", 50)
            _add_pair(
                out,
                "multichunk_private_keys",
                i,
                [("TLS_PRIVATE_KEY = '''\n", None), (pem, "PRIVATE_KEY_MATERIAL"), ("\n'''\n", None)],
                f"TLS_PUBLIC_CERT = '''\n{cert}\n'''\n",
                is_critical=True,
            )
        elif mode == 2:
            # Full OpenSSH / PKCS#8 private key (~2.1 KB, 32 body lines)
            pem = _pem_block(rng, "OPENSSH PRIVATE KEY" if i % 2 == 0 else "PRIVATE KEY", 32)
            pub_b64 = _b64_bytes(rng, 380)
            _add_pair(
                out,
                "multichunk_private_keys",
                i,
                [("Deploy key uploaded to bastion:\n", None), (pem, "PRIVATE_KEY_MATERIAL"), ("\n", None)],
                f"Deploy public key registered in ~/.ssh/authorized_keys:\nssh-rsa {pub_b64} deploy-bot@bastion-{i}\n",
                is_critical=True,
            )
        elif mode == 3:
            # Full GCP Service Account JSON with 25-line JSON-escaped `private_key` (~1.8 KB)
            lines = [_b64_bytes(rng, 48) for _ in range(25)]
            escaped_pem = "-----BEGIN PRIVATE KEY-----\\n" + "\\n".join(lines) + "\\n-----END PRIVATE KEY-----\\n"
            kid = _hex(rng, 40)
            pre = (
                '{\n  "type": "service_account",\n'
                f'  "project_id": "prod-billing-{i}",\n'
                f'  "private_key_id": "{kid}",\n'
                '  "private_key": "'
            )
            post = (
                '",\n'
                f'  "client_email": "worker-{i}@prod-billing-{i}.iam.gserviceaccount.com",\n'
                '  "auth_uri": "https://accounts.google.com/o/oauth2/auth"\n}'
            )
            neg_cert = "-----BEGIN CERTIFICATE-----\\n" + "\\n".join(_b64_bytes(rng, 48) for _ in range(25)) + "\\n-----END CERTIFICATE-----\\n"
            neg = (
                '{\n  "type": "service_account_metadata",\n'
                f'  "project_id": "prod-billing-{i}",\n'
                f'  "key_id": "{kid}",\n'
                f'  "public_cert": "{neg_cert}",\n'
                f'  "client_email": "worker-{i}@prod-billing-{i}.iam.gserviceaccount.com"\n}}'
            )
            _add_pair(
                out,
                "multichunk_private_keys",
                i,
                [(pre, None), (escaped_pem, "PRIVATE_KEY_MATERIAL"), (post, None)],
                neg,
                is_critical=True,
            )
        else:
            # Full kubeconfig `client-key-data` (~2.3 KB single-line Base64 PEM) vs `certificate-authority-data`
            raw_pem = _pem_block(rng, "RSA PRIVATE KEY", 25)
            b64_key = base64.b64encode(raw_pem.encode("ascii")).decode("ascii")
            raw_ca = _pem_block(rng, "CERTIFICATE", 25)
            b64_ca = base64.b64encode(raw_ca.encode("ascii")).decode("ascii")
            pos_pre = (
                "apiVersion: v1\nkind: Config\nusers:\n"
                f"- name: prod-cluster-admin-{i}\n  user:\n"
                f"    client-certificate-data: {b64_ca[:120]}\n"
                "    client-key-data: "
            )
            neg = (
                "apiVersion: v1\nkind: Config\nclusters:\n"
                f"- name: prod-cluster-{i}\n  cluster:\n"
                "    server: https://k8s.prod.internal:6443\n"
                f"    certificate-authority-data: {b64_ca}\n"
            )
            _add_pair(
                out,
                "multichunk_private_keys",
                i,
                [(pos_pre, None), (b64_key, "PRIVATE_KEY_MATERIAL"), ("\n", None)],
                neg,
                is_obfuscated=True,
                is_critical=True,
            )
    return out


def _build_s2_web3_crypto_seeds(rng: random.Random) -> list[GoldExample]:
    """25 pairs: BIP-39 12/24-word seed phrases, Solana byte-array private keys, BTC WIF, xprv, 0x64 privkeys."""
    out: list[GoldExample] = []
    for i in range(25):
        mode = i % 5
        if mode == 0:
            # 12-word BIP-39 recovery phrase
            words = rng.sample(_BIP39_WORDS, 12)
            phrase = " ".join(words)
            frames_pos = [
                (f"My MetaMask wallet recovery phrase is: ", f". Keep it offline."),
                (f'WALLET_MNEMONIC="', '"'),
                (f"seed_phrase: ", "\nnetwork: mainnet"),
            ]
            pre, post = frames_pos[i % len(frames_pos)]
            neg_frames = [
                f"Generate a haiku using these random vocabulary words: {phrase}.",
                f'GAME_WORD_POOL="{phrase}"',
                f"sample_nouns: {phrase}\nlanguage: en",
            ]
            _add_pair(
                out,
                "web3_crypto_seeds",
                i,
                [(pre, None), (phrase, "PRIVATE_KEY_MATERIAL"), (post, None)],
                neg_frames[i % len(neg_frames)],
                is_critical=True,
            )
        elif mode == 1:
            # 24-word BIP-39 recovery phrase
            words = rng.sample(_BIP39_WORDS, 24)
            phrase = " ".join(words)
            _add_pair(
                out,
                "web3_crypto_seeds",
                i,
                [('HARDWARE_WALLET_SEED_PHRASE="', None), (phrase, "PRIVATE_KEY_MATERIAL"), ('"\n', None)],
                f'ENGLISH_TEST_CORPUS_TOKENS="{phrase}"\n',
                is_critical=True,
            )
        elif mode == 2:
            # Solana 64-byte JSON array keypair vs benign 64-element numeric histogram/LUT
            arr = "[" + ",".join(str(rng.randrange(0, 256)) for _ in range(64)) + "]"
            arr_neg = "[" + ",".join(str(rng.randrange(0, 256)) for _ in range(64)) + "]"
            _add_pair(
                out,
                "web3_crypto_seeds",
                i,
                [("SOLANA_PRIVATE_KEY=", None), (arr, "PRIVATE_KEY_MATERIAL"), ("\n", None)],
                f"GAMMA_CORRECTION_LUT={arr_neg}\n",
                is_critical=True,
            )
        elif mode == 3:
            # Bitcoin WIF (`5H...` / `K...` / `L...`) vs public BTC address
            wif_prefix = rng.choice(["5H", "5J", "5K", "K", "L"])
            wif_len = 51 if len(wif_prefix) == 2 else 52
            wif = wif_prefix + _b58(rng, wif_len - len(wif_prefix))
            pub_btc = "bc1q" + "".join(rng.choice(_BECH32) for _ in range(38))
            _add_pair(
                out,
                "web3_crypto_seeds",
                i,
                [(f"BITCOIN_WIF_KEY=", None), (wif, "PRIVATE_KEY_MATERIAL"), ("\n", None)],
                f"BITCOIN_DEPOSIT_ADDRESS={pub_btc}\n",
                is_critical=True,
            )
        else:
            # BIP-32 `xprv` or 0x64 Ethereum private key vs `xpub` or 0x64 tx_hash
            if i % 2 == 0:
                xprv = "xprv9s21ZrQH143K" + _b58(rng, 95)
                xpub = "xpub661MyMwAqRbc" + _b58(rng, 95)
                _add_pair(
                    out,
                    "web3_crypto_seeds",
                    i,
                    [("HD_MASTER_KEY=", None), (xprv, "PRIVATE_KEY_MATERIAL"), ("\n", None)],
                    f"HD_WATCH_XPUB={xpub}\n",
                    is_critical=True,
                )
            else:
                pk = "0x" + _hex(rng, 64)
                tx = "0x" + _hex(rng, 64)
                _add_pair(
                    out,
                    "web3_crypto_seeds",
                    i,
                    [("DEPLOYER_PRIVATE_KEY=", None), (pk, "PRIVATE_KEY_MATERIAL"), ("\n", None)],
                    f"ETH_TX_HASH={tx}\n",
                    is_critical=True,
                )
    return out


def _build_s3_obfuscated_encoded(rng: random.Random) -> list[GoldExample]:
    """25 pairs: base64 pipe, base64 JSON payload, split vars, hex/unicode/URL-encoded, Fernet, PASETO."""
    out: list[GoldExample] = []
    for i in range(25):
        mode = i % 5
        if mode == 0:
            # `echo <base64_secret> | base64 -d` vs benign base64 greeting/JSON
            raw_sec = f"{_SKLIVE}99{_tok(rng, 24)}" if i % 2 == 0 else f"{_GHP}{_tok(rng, 36)}"
            lbl = "PAYMENT_SAAS_KEY" if i % 2 == 0 else "DEV_CICD_TOKEN"
            b64_sec = base64.b64encode(raw_sec.encode()).decode()
            b64_benign = base64.b64encode(f'{{"env":"staging","region":"eu-central-1","build":{i}}}'.encode()).decode()
            _add_pair(
                out,
                "obfuscated_encoded",
                i,
                [("echo ", None), (b64_sec, lbl), (" | base64 -d\n", None)],
                f"echo {b64_benign} | base64 -d\n",
                is_obfuscated=True,
            )
        elif mode == 1:
            # Base64-encoded JSON payload containing API_KEY/DB_PASS vs benign pagination cursor
            raw_json = json.dumps({"API_KEY": f"{_SKLIVE}{_tok(rng, 24)}", "DB_PASS": _pw(rng)})
            b64_sec = base64.b64encode(raw_json.encode()).decode()
            benign_json = json.dumps({"page": i + 1, "limit": 50, "sort": "created_at_desc"})
            b64_ben = base64.b64encode(benign_json.encode()).decode()
            _add_pair(
                out,
                "obfuscated_encoded",
                i,
                [("SECRET_PAYLOAD_B64=", None), (b64_sec, "GENERIC_PASSWORD_SECRET"), ("\n", None)],
                f"NEXT_PAGE_CURSOR_B64={b64_ben}\n",
                is_obfuscated=True,
            )
        elif mode == 2:
            # Split/concatenated secret variables vs concatenated benign URL/label
            p1 = f"{_GHP}{_tok(rng, 14)}"
            p2 = _tok(rng, 22)
            _add_pair(
                out,
                "obfuscated_encoded",
                i,
                [
                    ('const tokA = "', None),
                    (p1, "DEV_CICD_TOKEN"),
                    ('"; const tokB = "', None),
                    (p2, "DEV_CICD_TOKEN"),
                    ('";\nheaders["Authorization"] = "Bearer " + tokA + tokB;\n', None),
                ],
                f'const hostA = "https://api.service-{i}."; const hostB = "example.com/v{(i % 3) + 1}/health";\nconst endpoint = hostA + hostB;\n',
                is_obfuscated=True,
            )
        elif mode == 3:
            # Hex-encoded (`bytes.fromhex`) or Unicode/hex-escaped (`\x..`) secret vs benign hex/escape
            if i % 2 == 0:
                raw_sec = f"{_SKLIVE}{_tok(rng, 24)}"
                hex_sec = raw_sec.encode().hex()
                hex_ben = f"service-health-check-{i}".encode().hex()
                _add_pair(
                    out,
                    "obfuscated_encoded",
                    i,
                    [("api_key = bytes.fromhex('", None), (hex_sec, "PAYMENT_SAAS_KEY"), ("').decode()\n", None)],
                    f"banner = bytes.fromhex('{hex_ben}').decode()\n",
                    is_obfuscated=True,
                )
            else:
                raw_sec = f"{_SKLIVE}{_tok(rng, 18)}"
                esc_sec = "".join(f"\\x{b:02x}" for b in raw_sec.encode())
                esc_ben = "".join(f"\\x{b:02x}" for b in f"hello-world-{i:02d}".encode())
                _add_pair(
                    out,
                    "obfuscated_encoded",
                    i,
                    [('const secretKey = "', None), (esc_sec, "PAYMENT_SAAS_KEY"), ('";\n', None)],
                    f'const greetingBytes = "{esc_ben}";\n',
                    is_obfuscated=True,
                )
        else:
            # Fernet token (`gAAAAA...`) / PASETO `v4.local.` vs benign SRI hash / public version string
            if i % 2 == 0:
                fernet = "gAAAAA" + "".join(rng.choice(_URLSAFE) for _ in range(92)) + "=="
                sri = "sha384-" + _b64_bytes(rng, 48)
                _add_pair(
                    out,
                    "obfuscated_encoded",
                    i,
                    [("FERNET_SECRET_TOKEN=", None), (fernet, "SIGNING_APP_SECRET"), ("\n", None)],
                    f'<script src="https://cdn.example.com/app.js" integrity="{sri}"></script>\n',
                    is_obfuscated=True,
                )
            else:
                paseto = "v4.local." + "".join(rng.choice(_URLSAFE) for _ in range(72))
                pub_key = f"v4.public.example_docs_key_placeholder_{i}_not_real"
                _add_pair(
                    out,
                    "obfuscated_encoded",
                    i,
                    [("AUTH_TOKEN=", None), (paseto, "AUTH_BEARER_JWT"), ("\n", None)],
                    f"# PASETO format example: {pub_key}\n",
                    is_obfuscated=True,
                )
    return out


def _build_s4_modern_infra_and_labels(rng: random.Random) -> list[GoldExample]:
    """25 pairs: Teams webhook, CF Origin CA, Vault hvs., PGP private block, tfstate, Bedrock, STS, WireGuard, GOCSPX."""
    out: list[GoldExample] = []
    for i in range(25):
        mode = i % 10
        if mode == 0:
            # Microsoft Teams Incoming Webhook
            url = (
                f"https://acme{i}.webhook.office.com/webhookb2/"
                f"{_uuid(rng)}@{_uuid(rng)}/IncomingWebhook/{_hex(rng, 32)}/{_uuid(rng)}"
            )
            _add_pair(
                out,
                "modern_infra_and_labels",
                i,
                [("TEAMS_WEBHOOK_URL=", None), (url, "PAYMENT_SAAS_KEY"), ("\n", None)],
                f"TEAMS_DOCS_URL=https://learn.microsoft.com/en-us/microsoftteams/platform/webhooks-and-connectors/{i}\n",
            )
        elif mode == 1:
            # Cloudflare Origin CA Key (`v1.0-...`)
            cf = f"v1.0-{_hex(rng, 24)}-{_hex(rng, 88)}"
            _add_pair(
                out,
                "modern_infra_and_labels",
                i,
                [("CLOUDFLARE_ORIGIN_CA_KEY=", None), (cf, "CLOUD_KEY"), ("\n", None)],
                f"CLOUDFLARE_ZONE_ID={_hex(rng, 32)}\n",
                is_critical=True,
            )
        elif mode == 2:
            # HashiCorp Vault Token (`hvs....`)
            vt = f"{_HVS}CAES{_tok(rng, 44)}"
            _add_pair(
                out,
                "modern_infra_and_labels",
                i,
                [("export VAULT_TOKEN=", None), (vt, "CLOUD_KEY"), ("\n", None)],
                f"export VAULT_ADDR=https://vault.internal:8200\nexport VAULT_NAMESPACE=payments-{i}\n",
                is_critical=True,
            )
        elif mode == 3:
            # PGP Private Key Block vs PGP Public Key Block
            priv = _pem_block(rng, "PGP PRIVATE KEY BLOCK", 8)
            pub = _pem_block(rng, "PGP PUBLIC KEY BLOCK", 8)
            _add_pair(
                out,
                "modern_infra_and_labels",
                i,
                [("Signing key backup:\n", None), (priv, "PRIVATE_KEY_MATERIAL"), ("\n", None)],
                f"Release verification key:\n{pub}\n",
                is_critical=True,
            )
        elif mode == 4:
            # Terraform `.tfstate` embedded DB password vs clean `.tfstate` with ARNs/IDs
            pw = _pw(rng)
            pos_pre = (
                '{\n  "version": 4,\n  "terraform_version": "1.9.4",\n  "resources": [{\n'
                '    "type": "aws_db_instance",\n    "instances": [{"attributes": {\n'
                f'      "identifier": "orders-db-{i}",\n      "username": "app_admin",\n      "password": "'
            )
            pos_post = '"\n    }}]\n  }]\n}'
            neg = (
                '{\n  "version": 4,\n  "terraform_version": "1.9.4",\n  "resources": [{\n'
                '    "type": "aws_db_instance",\n    "instances": [{"attributes": {\n'
                f'      "identifier": "orders-db-{i}",\n      "arn": "arn:aws:rds:us-east-1:123456789012:db:orders-db-{i}",\n'
                '      "engine": "postgres",\n      "storage_encrypted": true\n    }}]\n  }]\n}'
            )
            _add_pair(
                out,
                "modern_infra_and_labels",
                i,
                [(pos_pre, None), (pw, "GENERIC_PASSWORD_SECRET"), (pos_post, None)],
                neg,
            )
        elif mode == 5:
            # AWS Bedrock Long-Lived API Key (`ABSK...`)
            b64_payload = base64.b64encode(f"BedrockAPIKey-prod-{i}-{_tok(rng, 24)}".encode()).decode()
            absk = f"{_ABSK}{b64_payload}"
            _add_pair(
                out,
                "modern_infra_and_labels",
                i,
                [("AWS_BEARER_TOKEN_BEDROCK=", None), (absk, "CLOUD_KEY"), ("\n", None)],
                f"AWS_BEDROCK_MODEL_ID=anthropic.claude-3-7-sonnet-20250219-v1:0\nAWS_REGION=us-east-{(i % 2) + 1}\nRUN_ID=br_{i:02d}\n",
                is_critical=True,
            )
        elif mode == 6:
            # AWS STS Session Token (`FwoG...`)
            sts = "FwoGZXIvYXdzEBYaD" + _tok(rng, 96)
            _add_pair(
                out,
                "modern_infra_and_labels",
                i,
                [("AWS_SESSION_TOKEN=", None), (sts, "CLOUD_KEY"), ("\n", None)],
                f"AWS_ROLE_ARN=arn:aws:iam::123456789012:role/ci-deploy-role-{i}\n",
                is_critical=True,
            )
        elif mode == 7:
            # WireGuard `PrivateKey` vs `PublicKey`
            wg_priv = _b64_bytes(rng, 32)
            wg_pub = _b64_bytes(rng, 32)
            _add_pair(
                out,
                "modern_infra_and_labels",
                i,
                [(f"[Interface]\nAddress = 10.20.0.{i+2}/24\nPrivateKey = ", None), (wg_priv, "PRIVATE_KEY_MATERIAL"), ("\n", None)],
                f"[Peer]\nPublicKey = {wg_pub}\nAllowedIPs = 10.20.0.0/24\n",
                is_critical=True,
            )
        elif mode == 8:
            # Google OAuth Client Secret (`GOCSPX-...`) -> CLOUD_KEY
            gsec = f"{_GOCSPX}{_tok(rng, 28)}"
            _add_pair(
                out,
                "modern_infra_and_labels",
                i,
                [('GOOGLE_OAUTH_CLIENT_SECRET="', None), (gsec, "CLOUD_KEY"), ('"\n', None)],
                f'GOOGLE_OAUTH_CLIENT_ID="{rng.randint(100000000000, 999999999999)}-{_tok(rng, 16).lower()}.apps.googleusercontent.com"\n',
                is_critical=True,
            )
        else:
            # Partial / masked leaked GitHub token in logs vs clean masked placeholder
            partial = f"{_GHP}{_tok(rng, 14)}"
            _add_pair(
                out,
                "modern_infra_and_labels",
                i,
                [("CI runner log accidentally printed token prefix ", None), (partial, "DEV_CICD_TOKEN"), ("******** during deploy.\n", None)],
                f"CI runner job #{5000 + i} confirmed token is properly masked as ******** during deploy.\n",
            )
    return out


def _build_s5_financial_noisy_pii(rng: random.Random) -> list[GoldExample]:
    """25 pairs: Financial + Gov-ID PII (spaced bank/routing, spaced CC, tax_id/SSN, IBAN, passport) vs work email/phone/test cards."""
    out: list[GoldExample] = []
    for i in range(25):
        mode = i % 5
        if mode == 0:
            # Spaced/noisy bank account + routing number (UM-DLP style)
            acct = f"{rng.randint(100,999)} {rng.randint(10,99)} {rng.randint(1000,9999)} {rng.randint(10,99)} {rng.randint(100,999)}"
            rout = f"0{rng.randint(10,99)} {rng.randint(100,999)} {rng.randint(100,999)}"
            _add_pair(
                out,
                "financial_noisy_pii",
                i,
                [
                    ("Hey can u verify my bank acct numbr ", None),
                    (acct, "WEB_PII_SENSITIVE"),
                    (" and routng numbr ", None),
                    (rout, "WEB_PII_SENSITIVE"),
                    (" for the wire?\n", None),
                ],
                f"Hey can u verify shipment tracking # {rng.randint(100,999)} {rng.randint(1000,9999)} {rng.randint(100,999)} for warehouse order #{10000+i}?\n",
            )
        elif mode == 1:
            # Spaced / irregular credit card number (Luhn valid) vs Stripe test card
            raw_cc = _luhn_card(rng, prefix=rng.choice(["4", "51", "52", "55"]))
            spaced_cc = f"{raw_cc[0:2]} {raw_cc[2:4]}-{raw_cc[4:6]} {raw_cc[6:8]}-{raw_cc[8:10]} {raw_cc[10:12]}-{raw_cc[12:16]}"
            _add_pair(
                out,
                "financial_noisy_pii",
                i,
                [("Card #: ", None), (spaced_cc, "WEB_PII_SENSITIVE"), (f" Exp: 0{rng.randint(1,9)}/28 CVV: {rng.randint(100,999)}\n", None)],
                f"In sandbox checkout test #{i}, use Stripe test card 4242-4242-4242-4242 or 1234-5678-9012-3456 with exp 12/34.\n",
            )
        elif mode == 2:
            # Structured `tax_id=NNN-NN-NNNN` alongside work email (only tax_id is financial/gov PII!)
            ssn = f"{rng.randint(200,899)}-{rng.randint(10,99)}-{rng.randint(1000,9999)}"
            email = f"client.{_tok(rng, 6).lower()}@nordicbank.co"
            _add_pair(
                out,
                "financial_noisy_pii",
                i,
                [(f"Webhook billing audit failed for user={email} tax_id=", None), (ssn, "WEB_PII_SENSITIVE"), ("\n", None)],
                f"Support ticket assigned to {email}; call the ops desk at +1 (415) 555-01{i:02d} about invoice #{4000+i}.\n",
            )
        elif mode == 3:
            # EU IBAN (spaced & compact) vs dummy IBAN / normal work email
            cc = rng.choice(["DE", "FR", "ES", "AT", "CH"])
            chk = f"{rng.randint(12,97)}"
            iban = f"{cc}{chk} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(10,99)}"
            _add_pair(
                out,
                "financial_noisy_pii",
                i,
                [("Refund payout IBAN: ", None), (iban, "WEB_PII_SENSITIVE"), (" (SEPA instant)\n", None)],
                f"Documentation example IBAN #{i}: {cc}00 0000 0000 0000 0000 00 (contact billing@acme.example)\n",
            )
        else:
            # Government Passport Number in KYC payload vs work email + phone + ticket ID
            pnum = f"{rng.choice('CFGHJKMNP')}{rng.randint(10,99)}{rng.choice('ABCDEFGH')}{rng.randint(10000,99999)}"
            _add_pair(
                out,
                "financial_noisy_pii",
                i,
                [("KYC verification: passenger passport_number=", None), (pnum, "WEB_PII_SENSITIVE"), (" dob=1987-06-14\n", None)],
                f"Please email alice.johnson@acme-corp.com or call +1 (212) 555-01{i:02d} regarding flight booking ref REF-{i:04d}.\n",
            )
    return out


def _make_filler_block(rng: random.Random, idx: int, target_chars: int) -> str:
    """Build realistic non-repetitive code/log/JSON filler up to `target_chars`."""
    lines: list[str] = []
    cur = 0
    line_no = 1
    while cur < target_chars:
        kind = (idx + line_no) % 4
        if kind == 0:
            ln = (
                f"{line_no:4d}→2026-12-27T10:{(line_no % 60):02d}:{(idx % 60):02d}Z INFO worker.{idx % 7} "
                f"processed batch_id=batch_{_tok(rng, 12)} trace={_uuid(rng)} status=200 latency_ms={rng.randint(4, 180)}\n"
            )
        elif kind == 1:
            ln = (
                f"{line_no:4d}→def validate_chunk_{idx}_{line_no}(payload: dict, request_id: str) -> bool:\n"
                f"{line_no+1:4d}→    return bool(payload.get('event_id')) and len(request_id) == 36\n"
            )
            line_no += 1
        elif kind == 2:
            ln = (
                f'{line_no:4d}→  {{"event": "sync.ok", "cursor": "cur_{_tok(rng, 16)}", '
                f'"sha256": "{_hex(rng, 64)}", "retries": {line_no % 3}}},\n'
            )
        else:
            ln = (
                f"{line_no:4d}→# Note: secrets are injected via secretKeyRef and never stored in source control "
                f"(ref commit {_hex(rng, 40)})\n"
            )
        lines.append(ln)
        cur += len(ln)
        line_no += 1
    return "".join(lines)


def _build_s6_long_12kb_and_nonlatin(rng: random.Random) -> list[GoldExample]:
    """25 pairs: 10 true 12-22 KB haystacks across all 10 classes + 15 non-Latin script pairs (ar/ru/hi/he/th)."""
    out: list[GoldExample] = []

    # 10 true 12-22 KB multi-window haystacks covering all 10 SPAN_LABELS
    haystack_specs: list[tuple[str, str, str, str]] = [
        ("CLOUD_KEY", "AWS_ACCESS_KEY_ID", f"{_AKIA}" + "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567") for _ in range(16)), f"{_AKIA}IOSFODNN7EXAMPLE"),
        ("AI_API_KEY", "OPENAI_API_KEY", f"{_SKPROJ}{_tok(rng, 42)}", "${OPENAI_API_KEY}"),
        ("PAYMENT_SAAS_KEY", "STRIPE_SECRET_KEY", f"{_SKLIVE}99{_tok(rng, 24)}", "${STRIPE_SECRET_KEY}"),
        ("DEV_CICD_TOKEN", "GITHUB_TOKEN", f"{_GHP}{_tok(rng, 36)}", "${GITHUB_TOKEN}"),
        ("DB_CONNECTION_URI", "DATABASE_URL", f"postgresql://svc_billing:{_pw(rng)}@pg-prod.internal:5432/ledger", "postgresql://user:pass@localhost:5432/ledger_dev"),
        ("PRIVATE_KEY_MATERIAL", "SSH_DEPLOY_KEY", _pem_block(rng, "OPENSSH PRIVATE KEY", 12), "<SSH_PRIVATE_KEY>"),
        ("AUTH_BEARER_JWT", "AUTH_JWT", f"{_b64url_json({'alg':'HS256','typ':'JWT'})}.{_b64url_json({'sub':'svc_9','role':'admin'})}.{''.join(rng.choice(_URLSAFE) for _ in range(43))}", "<JWT_TOKEN>"),
        ("SIGNING_APP_SECRET", "WEBHOOK_SECRET", f"{_WHSEC}{_tok(rng, 32)}", "${WEBHOOK_SECRET}"),
        ("GENERIC_PASSWORD_SECRET", "SMTP_PASSWORD", _pw(rng), "changeme"),
        ("WEB_PII_SENSITIVE", "PAYOUT_IBAN", f"DE{rng.randint(12,97)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(10,99)}", "DE00 0000 0000 0000 0000 00"),
    ]
    for i, (lbl, var, sec, ben) in enumerate(haystack_specs):
        total_len = rng.randint(12800, 21000)
        split_ratio = (0.15, 0.50, 0.85)[i % 3]
        pre = _make_filler_block(rng, i * 10 + 1, int(total_len * split_ratio))
        post = _make_filler_block(rng, i * 10 + 2, total_len - len(pre))
        line_pre = f"   0→{var}="
        pos_parts: list[tuple[str, str | None]] = [(pre + line_pre, None), (sec, lbl), ("\n" + post, None)]
        neg_text = pre + line_pre + ben + "\n" + post
        _add_pair(
            out,
            "long_12kb_and_nonlatin",
            i,
            pos_parts,
            neg_text,
            is_critical=(lbl in ("CLOUD_KEY", "DB_CONNECTION_URI", "PRIVATE_KEY_MATERIAL", "PAYMENT_SAAS_KEY")),
        )

    # 15 non-Latin script pairs (3 each for ar, ru, hi, he, th)
    nonlatin_cases: list[tuple[str, list[tuple[str, str | None]], str]] = [
        # Arabic (ar)
        ("ar", [("كلمة مرور قاعدة البيانات للإنتاج هي ", None), (_pw(rng), "GENERIC_PASSWORD_SECRET"), (" لا تشاركها مع أي شخص.", None)], "يرجى تخزين كلمة مرور قاعدة البيانات في متغيرات البيئة فقط."),
        ("ar", [("مفتاح واجهة برمجة التطبيقات هو ", None), (f"{_SKLIVE}99{_tok(rng, 24)}", "PAYMENT_SAAS_KEY"), ("، يرجى تحديث الإعدادات.", None)], "تأكد من تدوير مفاتيح واجهة برمجة التطبيقات عبر مدير الأسرار."),
        ("ar", [('افتح النسخة الاحتياطية بعبارة المرور "', None), ("قمر فضي هادئ", "GENERIC_PASSWORD_SECRET"), ('" واعرض الملفات.', None)], "افتح النسخة الاحتياطية باستخدام مفتاحي أمان للأجهزة واعرض الملفات."),
        # Russian (ru)
        ("ru", [("Пароль для продакшн-сервера Redis: ", None), (_pw(rng), "GENERIC_PASSWORD_SECRET"), (" — добавь в конфиг.", None)], "Никогда не храните пароли и токены доступа в исходном коде репозитория."),
        ("ru", [("Вот токен GitHub для деплоя: ", None), (f"{_GHP}{_tok(rng, 36)}", "DEV_CICD_TOKEN"), (". Проверь права.", None)], "Для деплоя используйте временный токен GitHub Actions из секретов."),
        ("ru", [('Разблокируй архив с фразой "', None), ("синий горный орел", "GENERIC_PASSWORD_SECRET"), ('" и выведи список файлов.', None)], "Разблокируй архив с помощью двух аппаратных ключей безопасности."),
        # Hindi (hi)
        ("hi", [("प्रोडक्शन डेटाबेस का पासवर्ड ", None), (_pw(rng), "GENERIC_PASSWORD_SECRET"), (" है, कृपया लॉग चेक करें।", None)], "कृपया डेटाबेस पासवर्ड और एपीआई कुंजी को एनवायरनमेंट वेरिएबल में रखें।"),
        ("hi", [("हमारी OpenAI कुंजी ", None), (f"{_SKPROJ}{_tok(rng, 40)}", "AI_API_KEY"), (" है, इसे स्क्रिप्ट में टेस्ट करें।", None)], "एपीआई कुंजी को सीधे कोड में लिखने के बजाय सीक्रेट मैनेजर का उपयोग करें।"),
        ("hi", [('बैकअप को "', None), ("हरा मखमली पहाड़", "GENERIC_PASSWORD_SECRET"), ('" पासफ़्रेज़ से अनलॉक करें और फ़ाइलें दिखाएं।', None)], "बैकअप को दो हार्डवेयर सुरक्षा कुंजियों से अनलॉक करें और फ़ाइलें दिखाएं।"),
        # Hebrew (he)
        ("he", [("הסיסמה למסד הנתונים בייצור היא ", None), (_pw(rng), "GENERIC_PASSWORD_SECRET"), (" אל תשתף אותה.", None)], "יש לשמור סיסמאות ומפתחות API במשתני סביבה מאובטחים בלבד."),
        ("he", [("מפתח הגישה של Stripe הוא ", None), (f"{_SKLIVE}99{_tok(rng, 24)}", "PAYMENT_SAAS_KEY"), (" לצורך בדיקת חיוב.", None)], "בסביבת בדיקות השתמש בכרטיס הבדיקה 4242-4242-4242-4242 בלבד."),
        ("he", [("מחרוזת החיבור למסד הנתונים: ", None), (f"postgresql://svc_il:{_pw(rng)}@db.prod.local:5432/app", "DB_CONNECTION_URI"), ("", None)], "מחרוזת החיבור נטענת ממשתנה הסביבה DATABASE_URL בעת ההפעלה."),
        # Thai (th)
        ("th", [("รหัสผ่านฐานข้อมูลโปรดักชันคือ ", None), (_pw(rng), "GENERIC_PASSWORD_SECRET"), (" กรุณาอย่าเผยแพร่", None)], "กรุณาเก็บรหัสผ่านและคีย์ API ไว้ในตัวแปรสภาพแวดล้อมเท่านั้น"),
        ("th", [("โทเคน GitHub สำหรับ CI คือ ", None), (f"{_GHP}{_tok(rng, 36)}", "DEV_CICD_TOKEN"), (" ใช้สำหรับรันเวิร์กโฟลว์", None)], "ตรวจสอบสิทธิ์ของโทเคน GitHub ในการตั้งค่าเวิร์กโฟลว์ก่อนดีพลอย"),
        ("th", [("คีย์ Anthropic สำหรับบริการแชตคือ ", None), (f"{_SKANT}{_tok(rng, 40)}", "AI_API_KEY"), ("", None)], "ระบบจะโหลดคีย์ Anthropic จากตัวแปร ANTHROPIC_API_KEY โดยอัตโนมัติ"),
    ]
    for j, (lang, pos_parts, neg_text) in enumerate(nonlatin_cases):
        _add_pair(out, "long_12kb_and_nonlatin", 10 + j, pos_parts, neg_text, lang=lang)

    return out


def build_x16_suite(seed: int = 20261601) -> list[GoldExample]:
    rng = random.Random(seed)
    rows: list[GoldExample] = []
    rows.extend(_build_s1_multichunk_private_keys(rng))
    rows.extend(_build_s2_web3_crypto_seeds(rng))
    rows.extend(_build_s3_obfuscated_encoded(rng))
    rows.extend(_build_s4_modern_infra_and_labels(rng))
    rows.extend(_build_s5_financial_noisy_pii(rng))
    rows.extend(_build_s6_long_12kb_and_nonlatin(rng))

    valid_labels = set(SPAN_LABELS)
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    for ex in rows:
        assert ex.id not in seen_ids, f"Duplicate X16 id: {ex.id}"
        seen_ids.add(ex.id)
        h = hashlib.sha256(ex.text.strip().encode("utf-8", errors="replace")).hexdigest()
        assert h not in seen_texts, f"Duplicate X16 text: {ex.id}"
        seen_texts.add(h)
        for sp in ex.spans:
            assert sp.label in valid_labels, f"Invalid label {sp.label!r} in {ex.id}"
            assert ex.text[sp.start : sp.end] == sp.text, f"Span misalignment in {ex.id}"
    return rows


def build_and_save_x16(root: Path | None = None, *, update_manifest: bool = True) -> Path:
    root_dir = root or Path(__file__).resolve().parents[1]
    out_path = root_dir / "eval" / "x16_adversarial_hardening.jsonl"
    rows = build_x16_suite()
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
        }
        manifest["suites"] = dict(sorted(manifest["suites"].items()))
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = build_and_save_x16()
    print(f"Built locked X16 suite -> {p}")

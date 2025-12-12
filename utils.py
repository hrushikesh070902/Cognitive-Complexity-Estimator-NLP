import re
import numpy as np
import unicodedata
from wordfreq import zipf_frequency

# basic text clean


def clean_text(s: str) -> str:
    s = re.sub(r"[\x00-\x1F]+", " ", str(s))
    s = re.sub(r"\s+", " ", s).strip()
    return s

# syntactic features


def syntactic_features(doc):
    """Dependency-based complexity (no benepar)."""
    sents = list(doc.sents)
    sent_count = len(sents)
    tokens = [t for t in doc if not t.is_space]
    token_count = len(tokens)
    avg_sent_len = token_count / max(1, sent_count)

    def depth(tok):
        d, cur = 0, tok
        for _ in range(len(doc) + 5):
            if cur.head == cur:
                break
            cur = cur.head
            d += 1
        return d

    depths = [depth(t) for t in tokens] or [0]
    dep_depth_max = float(max(depths))
    dep_depth_mean = float(np.mean(depths))

    n_subord = sum(1 for t in tokens if t.dep_ == "mark")
    n_aux = sum(1 for t in tokens if t.pos_ == "AUX")
    n_verb = sum(1 for t in tokens if t.pos_ == "VERB")
    n_noun = sum(1 for t in tokens if t.pos_ == "NOUN")
    n_adj = sum(1 for t in tokens if t.pos_ == "ADJ")
    n_adv = sum(1 for t in tokens if t.pos_ == "ADV")
    n_punct = sum(1 for t in tokens if t.is_punct)

    return dict(
        sent_count=sent_count,
        token_count=token_count,
        avg_sent_len=avg_sent_len,
        dep_depth_max=dep_depth_max,
        dep_depth_mean=dep_depth_mean,
        subordinator_ratio=n_subord / max(1, token_count),
        aux_ratio=n_aux / max(1, token_count),
        verb_ratio=n_verb / max(1, token_count),
        noun_ratio=n_noun / max(1, token_count),
        adj_ratio=n_adj / max(1, token_count),
        adv_ratio=n_adv / max(1, token_count),
        punct_ratio=n_punct / max(1, token_count),
    )

# lexical features


def lexical_features(doc):
    words = [t.text.lower() for t in doc if t.is_alpha]
    n_words = len(words)
    if n_words == 0:
        return dict(
            n_words=0,
            avg_word_len=0.0,
            pct_long_words=0.0,
            zipf_mean=np.nan,
            zipf_q10=np.nan,
            zipf_q90=np.nan,
            ttr=0.0,
            hapax_ratio=0.0,
        )

    avg_word_len = float(np.mean([len(w) for w in words]))
    pct_long = sum(1 for w in words if len(w) >= 7) / n_words

    z = np.array([zipf_frequency(w, "en") for w in words], dtype=float)
    zipf_mean = float(np.nanmean(z))
    zipf_q10 = float(np.nanpercentile(z, 10))
    zipf_q90 = float(np.nanpercentile(z, 90))

    from collections import Counter

    c = Counter(words)
    ttr = len(c) / n_words
    hapax_ratio = sum(1 for _, v in c.items() if v == 1) / len(c)

    return dict(
        n_words=n_words,
        avg_word_len=avg_word_len,
        pct_long_words=pct_long,
        zipf_mean=zipf_mean,
        zipf_q10=zipf_q10,
        zipf_q90=zipf_q90,
        ttr=ttr,
        hapax_ratio=hapax_ratio,
    )


# cohesion features
CONNECTIVES = {
    "however",
    "therefore",
    "moreover",
    "furthermore",
    "consequently",
    "thus",
    "nevertheless",
    "nonetheless",
    "additionally",
    "instead",
    "otherwise",
    "because",
    "since",
    "although",
    "though",
    "whereas",
    "while",
    "hence",
}


def cohesion_features(doc):
    tokens = [t for t in doc if not t.is_space]
    token_count = len(tokens)

    conn = sum(1 for t in tokens if t.text.lower() in CONNECTIVES)
    conn_density = conn / max(1, token_count)

    pron = sum(1 for t in tokens if t.pos_ == "PRON")
    pron_ratio = pron / max(1, token_count)

    sents = list(doc.sents)

    def content_set(span):
        return {
            t.lemma_.lower()
            for t in span
            if t.is_alpha and t.pos_ in {"NOUN", "VERB", "ADJ", "ADV"}
        }

    overlaps = []
    for a, b in zip(sents, sents[1:]):
        A, B = content_set(a), content_set(b)
        if A or B:
            overlaps.append(len(A & B) / max(1, len(A | B)))
    overlap_mean = float(np.mean(overlaps)) if overlaps else 0.0

    return dict(
        connective_density=conn_density,
        pronoun_ratio=pron_ratio,
        sentence_overlap=overlap_mean,
    )

# surprisal (distilgpt2)


def surprisal_stats(text, tok, lm, device):
    import torch
    import numpy as np

    with torch.no_grad():
        enc = tok(text, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        out = lm(**enc, labels=enc["input_ids"])
        loss = float(out.loss.item())
        ppl = float(np.exp(loss))
    return {"mean_surprisal": loss, "perplexity": ppl}


def build_numeric_feature_vector(
    text: str,
    nlp,
    feature_cols,
    use_surprisal: bool,
    tok=None,
    lm=None,
    device: str = "cpu",
):
    """Compute numeric features in the exact order of feature_cols."""
    text = clean_text(text)
    doc = nlp(text)

    syn = syntactic_features(doc)
    lex = lexical_features(doc)
    coh = cohesion_features(doc)

    feat_dict = {**syn, **lex, **coh}

    if use_surprisal:
        sup = surprisal_stats(doc.text, tok, lm, device)
        feat_dict.update(sup)
    else:
        if "mean_surprisal" in feature_cols:
            feat_dict["mean_surprisal"] = 0.0
        if "perplexity" in feature_cols:
            feat_dict["perplexity"] = 0.0

    # Order features consistently
    vec = np.array([feat_dict.get(c, 0.0) for c in feature_cols], dtype=float)
    return vec, text

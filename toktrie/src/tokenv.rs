use std::sync::Arc;

use crate::{TokRxInfo, TokTrie, TokenId};

/// Abstraction over tokenizer implementations.
///
/// Provides access to the associated [`TokTrie`] and tokenization of byte
/// sequences. In particular, implementations can provide an alternative
/// tokenization appropriate to a specific tokenizer, rather than the
/// greedy tokenization which [`TokTrie`] provides by default. Concrete
/// implementations live in companion crates such as
/// `toktrie_hf_tokenizers` and `toktrie_tiktoken`.
pub trait TokenizerEnv: Send {
    /// Associated trie.
    fn tok_trie(&self) -> &TokTrie;

    /// Tokenize a given byte sequence.
    /// It may or may not interpret <|special_tokens|> as special.
    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId>;

    /// Tokenize a given byte sequence.
    /// It will interpret text starting with SPECIAL_TOKEN_MARKER as special tokens.
    /// Returns tokens, and number of tokens are should never be re-tokenized
    /// (because they were specified using the special token marker).
    fn tokenize_bytes_marker(&self, s: &[u8]) -> (Vec<TokenId>, usize) {
        let mut idx = 0;
        let ff = TokTrie::SPECIAL_TOKEN_MARKER;
        let mut result = Vec::new();
        let trie = self.tok_trie();
        let mut num_fixed_tokens = 0;
        while idx < s.len() {
            let normal_len = s[idx..]
                .iter()
                .position(|&x| x == ff)
                .unwrap_or(s.len() - idx);
            if normal_len != 0 {
                let new_tokens = self.tokenize_bytes(&s[idx..idx + normal_len]);
                for (idx, t) in new_tokens.iter().enumerate() {
                    if trie.is_special_token(*t) {
                        num_fixed_tokens = result.len() + idx + 1;
                    }
                }
                result.extend_from_slice(&new_tokens);
                idx += normal_len;
            }
            if idx >= s.len() {
                break;
            }
            if let Some((consumed, id)) = parse_marker_token(trie, &s[idx..]) {
                result.push(id);
                num_fixed_tokens = result.len();
                idx += consumed;
            } else {
                idx += 1; // skip unrecognized ff
            }
        }

        (result, num_fixed_tokens)
    }

    /// Like [`tokenize_bytes_marker`](Self::tokenize_bytes_marker), but validates
    /// every plain (non-`0xFF`) byte segment against `TokTrie` so that only
    /// non-empty, non-special tokens whose trie bytes exactly match the input
    /// are emitted.
    ///
    /// Returns `(tokens, num_fixed_tokens, covered_bytes)` where `tokens`
    /// exactly encodes `s[..covered_bytes]`. If a plain segment cannot be
    /// encoded exactly in `TokTrie` (or an unrecognized `0xFF` byte is
    /// encountered), tokenization stops and `covered_bytes < s.len()` leaves the
    /// remaining suffix pending for the caller.
    fn tokenize_bytes_marker_exact(&self, s: &[u8]) -> (Vec<TokenId>, usize, usize) {
        let mut idx = 0;
        let ff = TokTrie::SPECIAL_TOKEN_MARKER;
        let mut result = Vec::new();
        let trie = self.tok_trie();
        let mut num_fixed_tokens = 0;
        while idx < s.len() {
            let normal_len = s[idx..]
                .iter()
                .position(|&x| x == ff)
                .unwrap_or(s.len() - idx);
            if normal_len != 0 {
                let slice = &s[idx..idx + normal_len];
                let (plain_tokens, covered) = tokenize_plain_slice(self, slice);
                idx += covered;
                if result.is_empty() && (idx == s.len() || covered < normal_len) {
                    return (plain_tokens, 0, idx);
                }
                if result.is_empty() {
                    result = plain_tokens;
                } else {
                    result.extend_from_slice(&plain_tokens);
                }
                if covered < normal_len {
                    break;
                }
            }
            if idx >= s.len() {
                break;
            }
            if let Some((consumed, id)) = parse_marker_token(trie, &s[idx..]) {
                result.push(id);
                num_fixed_tokens = result.len();
                idx += consumed;
            } else {
                break;
            }
        }

        (result, num_fixed_tokens, idx)
    }

    /// Tokenize a string coming from user. It may or may not interpret <|special_tokens|> as special.
    fn tokenize(&self, s: &str) -> Vec<TokenId> {
        self.tokenize_bytes(s.as_bytes())
    }

    /// Tokenize a string. It will interpret <|special_tokens|> as special.
    fn tokenize_special(&self, s: &str) -> Vec<TokenId> {
        self.tokenize_bytes_special(s.as_bytes())
    }

    /// Tokenize a byte slice. It will interpret <|special_tokens|> as special.
    fn tokenize_bytes_special(&self, s: &[u8]) -> Vec<TokenId> {
        self.tokenize_bytes(s)
    }

    /// End of sentence token
    fn eos_token(&self) -> TokenId {
        self.tok_trie().eos_token()
    }

    /// If this returns true, this tokenizer always returns canonical tokenizations
    /// and can be used for forcing tokens.
    /// Non-canonical tokenizers will typically just use TokTrie::greedy_tokenize().
    fn tokenize_is_canonical(&self) -> bool {
        true
    }
}

pub type TokEnv = Arc<dyn TokenizerEnv + Sync + 'static>;

pub struct TokEnvWithTrie {
    base_env: TokEnv,
    tok_trie: TokTrie,
}

impl TokEnvWithTrie {
    pub fn new(base_env: TokEnv, tok_trie: TokTrie) -> Self {
        Self { base_env, tok_trie }
    }
}

impl TokenizerEnv for TokEnvWithTrie {
    fn tok_trie(&self) -> &TokTrie {
        &self.tok_trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        self.base_env.tokenize_bytes(s)
    }
}

/// Parse a special token of the form \xFF [ 1 2 3 4 ]
/// The initial \xFF is not included in the input.
/// Returns the number of bytes consumed and the token id.
pub fn parse_numeric_token(s: &[u8]) -> Option<(usize, TokenId)> {
    let spec_len = s[0..std::cmp::min(s.len(), 20)]
        .iter()
        .position(|&x| x == b']');
    if let Some(spec_len) = spec_len {
        if s[0] != b'[' {
            return None;
        }
        let inner_bytes = &s[1..spec_len];
        if let Ok(inner_str) = std::str::from_utf8(inner_bytes) {
            if let Ok(id) = inner_str.parse::<u32>() {
                return Some((spec_len + 1, id as TokenId));
            }
        }
    }
    None
}

fn parse_marker_token(trie: &TokTrie, s: &[u8]) -> Option<(usize, TokenId)> {
    debug_assert_eq!(s.first().copied(), Some(TokTrie::SPECIAL_TOKEN_MARKER));
    if s.len() > 3 && s[1] == b'<' {
        // tokenize \xff<foobar> as special token <foobar>
        let spec_len = s[1..std::cmp::min(s.len(), 101)]
            .iter()
            .position(|&x| x == b'>')?;
        let spec_token = &s[..spec_len + 2];
        let id = trie.token_id_at_bytes(spec_token)?;
        Some((spec_len + 2, id))
    } else if s.len() > 1 {
        // tokenize \xff[1234] as token 1234
        let (n_bytes, tok_id) = parse_numeric_token(&s[1..])?;
        if tok_id < trie.vocab_size() as u32 {
            Some((n_bytes + 1, tok_id))
        } else {
            None
        }
    } else {
        None
    }
}

fn tokenize_plain_slice<E: TokenizerEnv + ?Sized>(env: &E, slice: &[u8]) -> (Vec<TokenId>, usize) {
    let trie = env.tok_trie();
    let cb_tokens = env.tokenize_bytes(slice);

    let mut left_tok = 0;
    let mut left_pos = 0;

    // Fast path: scan `cb_tokens` in place and return it directly when every
    // token is ordinary and matches `slice` exactly.
    while left_tok < cb_tokens.len() {
        let tb = trie.token(cb_tokens[left_tok]);
        if !tb.is_empty()
            && tb[0] != TokTrie::SPECIAL_TOKEN_MARKER
            && slice[left_pos..].starts_with(tb)
        {
            left_pos += tb.len();
            left_tok += 1;
        } else {
            break;
        }
    }

    if left_tok == cb_tokens.len() && left_pos == slice.len() {
        return (cb_tokens, slice.len());
    }

    let mut prefix: Vec<TokenId> = Vec::with_capacity(cb_tokens.len());
    prefix.extend_from_slice(&cb_tokens[..left_tok]);

    while left_tok < cb_tokens.len() {
        let t = cb_tokens[left_tok];
        let tb = trie.token(t);
        if !tb.is_empty()
            && tb[0] != TokTrie::SPECIAL_TOKEN_MARKER
            && slice[left_pos..].starts_with(tb)
        {
            prefix.push(t);
            left_pos += tb.len();
            left_tok += 1;
        } else if tb.len() > 1
            && tb[0] == TokTrie::SPECIAL_TOKEN_MARKER
            && slice[left_pos..].starts_with(&tb[1..])
        {
            if let Some(repaired) = trie.tokenize_exact(&tb[1..]) {
                prefix.extend_from_slice(&repaired);
                left_pos += tb.len() - 1;
                left_tok += 1;
            } else {
                break;
            }
        } else {
            break;
        }
    }

    if left_pos == slice.len() {
        return (prefix, slice.len());
    }

    // Match trailing callback tokens against the end of `slice[left_pos..]` so
    // fallback repair is limited to the span that actually differs.
    let mut suffix: Vec<TokenId> = Vec::new();
    let mut right_tok = cb_tokens.len();
    let mut right_pos = slice.len();

    while right_tok > left_tok && right_pos > left_pos {
        let t = cb_tokens[right_tok - 1];
        let tb = trie.token(t);
        if !tb.is_empty()
            && tb[0] != TokTrie::SPECIAL_TOKEN_MARKER
            && slice[left_pos..right_pos].ends_with(tb)
        {
            suffix.push(t);
            right_pos -= tb.len();
            right_tok -= 1;
        } else if tb.len() > 1
            && tb[0] == TokTrie::SPECIAL_TOKEN_MARKER
            && slice[left_pos..right_pos].ends_with(&tb[1..])
        {
            if let Some(repaired) = trie.tokenize_exact(&tb[1..]) {
                for &rt in repaired.iter().rev() {
                    suffix.push(rt);
                }
                right_pos -= tb.len() - 1;
                right_tok -= 1;
            } else {
                break;
            }
        } else {
            break;
        }
    }

    if let Some(mid) = trie.tokenize_exact(&slice[left_pos..right_pos]) {
        prefix.extend_from_slice(&mid);
        prefix.extend(suffix.into_iter().rev());
        return (prefix, slice.len());
    }

    if right_pos < slice.len() {
        if let Some(rest) = trie.tokenize_exact(&slice[left_pos..]) {
            prefix.extend_from_slice(&rest);
            return (prefix, slice.len());
        }
    }

    if left_pos > 0 {
        if let Some(all) = trie.tokenize_exact(slice) {
            return (all, slice.len());
        }
    }

    (prefix, left_pos)
}

pub struct ApproximateTokEnv {
    trie: TokTrie,
    canonical: bool,
}

impl ApproximateTokEnv {
    pub fn new(trie: TokTrie) -> Self {
        Self {
            trie,
            canonical: false,
        }
    }

    // this is mostly used for testing
    pub fn single_byte() -> Self {
        let mut words = (0..=255).map(|x| vec![x]).collect::<Vec<_>>();
        // add some special tokens to play with
        words.push(b"\xFF<|tool|>".to_vec());
        words.push(b"\xFF<|/tool|>".to_vec());
        words.push(b"\xFF<|user|>".to_vec());
        words.push(b"\xFF<|system|>".to_vec());
        words.push(b"\xFF<|assistant|>".to_vec());
        words.push(b"\xFF<|end|>".to_vec());
        let info = TokRxInfo {
            vocab_size: words.len() as u32,
            tok_eos: words.len() as u32 - 1,
            tok_bos: None,
            tok_pad: None,
            tok_unk: None,
            tok_end_of_turn: None,
        };
        let mut r = ApproximateTokEnv::new(TokTrie::from(&info, &words));
        r.canonical = true;
        r
    }

    pub fn single_byte_env() -> TokEnv {
        Arc::new(Self::single_byte())
    }
}

impl TokenizerEnv for ApproximateTokEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        self.trie.greedy_tokenize(s)
    }

    fn tokenize_is_canonical(&self) -> bool {
        self.canonical
    }
}

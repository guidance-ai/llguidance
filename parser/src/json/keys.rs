use anyhow::{ensure, Result};
use derivre::{ExprRef, RegexBuilder};
use indexmap::IndexSet;

// Rejecting the closing quote of a repeated name must leave a longer name
// available. Check the actual quoted key language, including exclusions.
pub(super) fn check_extensions(builder: &RegexBuilder, key: ExprRef) -> Result<()> {
    let mut rx = builder.to_regex_limited(key, 10_000)?;
    let mut states = IndexSet::from([rx.initial_state()]);
    let mut i = 0;
    while let Some(&state) = states.get_index(i) {
        i += 1;
        ensure!(
            states.len() <= 10_000,
            "too many states in JSON key pattern"
        );
        let quote = rx.transition(state, b'"');
        let mut must_close = rx.is_accepting(quote);
        for b in 0..=255 {
            let next = rx.transition(state, b);
            if !next.is_dead() {
                must_close &= b == b'"';
                states.insert(next);
            }
        }
        ensure!(
            !must_close,
            "json_unique_keys requires extendable key patterns"
        );
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct Cursor {
    container: Option<usize>,
    string: Option<usize>,
    key: bool,
    escaped: bool,
}

// Only structural bytes need undo records. A container's opening record
// identifies its scope even when the trie walks into and out of nested values.
#[derive(Clone, Default)]
pub(crate) struct JsonKeys {
    bytes: Vec<u8>,
    names: IndexSet<(usize, String)>,
    history: Vec<(usize, Cursor, usize)>,
    cursor: Cursor,
}

impl JsonKeys {
    pub fn try_push(&mut self, b: u8) -> bool {
        let pos = self.bytes.len();
        let count = self.names.len();
        self.bytes.push(b);
        let mut c = self.cursor;
        if let Some(start) = c.string {
            if c.escaped {
                c.escaped = false;
            } else if b == b'\\' {
                c.escaped = true;
            } else if b == b'"' {
                if c.key {
                    let name = serde_json::from_slice::<String>(&self.bytes[start..]);
                    if !name.is_ok_and(|s| self.names.insert((c.container.unwrap(), s))) {
                        self.bytes.pop();
                        return false;
                    }
                    c.key = false;
                }
                c.string = None;
            } else {
                return true;
            }
        } else {
            match b {
                b'{' | b'[' => {
                    c.container = Some(self.history.len());
                    c.key = b == b'{';
                }
                b'}' | b']' => {
                    if let Some(i) = c.container {
                        c = self.history[i].1;
                    }
                }
                b',' => {
                    c.key = c
                        .container
                        .is_some_and(|i| self.bytes[self.history[i].0] == b'{')
                }
                b'"' => c.string = Some(pos),
                _ => return true,
            }
        }
        self.history.push((pos, self.cursor, count));
        self.cursor = c;
        true
    }

    pub fn truncate(&mut self, len: usize) {
        while self.history.last().is_some_and(|e| e.0 >= len) {
            let (_, cursor, count) = self.history.pop().unwrap();
            self.cursor = cursor;
            self.names.truncate(count);
        }
        self.bytes.truncate(len);
    }

    pub fn pop_bytes(&mut self, n: usize) {
        self.truncate(self.bytes.len() - n);
    }
}

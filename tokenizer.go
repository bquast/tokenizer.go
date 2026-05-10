// tokenizer.go — Standalone BPE tokenizer for SmolLM2 (GGUF).
// Compiles to WebAssembly to provide a modular tokenization service.

package main

import (
	"encoding/binary"
	"strings"
	"syscall/js"
)

// ── GGUF Minimal Parser ──────────────────────────────────────────────────────

type cur struct {
	d []byte
	p int
}

func (c *cur) u32() uint32 { v := binary.LittleEndian.Uint32(c.d[c.p:]); c.p += 4; return v }
func (c *cur) u64() uint64 { v := binary.LittleEndian.Uint64(c.d[c.p:]); c.p += 8; return v }
func (c *cur) str() string {
	n := int(c.u64())
	s := string(c.d[c.p : c.p+n])
	c.p += n
	return s
}

func (c *cur) readVal(tag uint32) any {
	switch tag {
	case 8: return c.str()
	case 9: // array
		et := c.u32()
		n := c.u64()
		a := make([]any, n)
		for i := range a { a[i] = c.readVal(et) }
		return a
	default:
		lengths := map[uint32]int{0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
		if l, ok := lengths[tag]; ok { c.p += l; return nil }
		return nil
	}
}

// ── Tokenizer Logic ──────────────────────────────────────────────────────────

type Tokenizer struct {
	vocab         map[string]int
	revVocab      []string
	merges        map[[2]string]int
	byteEncoder   [256]rune
	specialTokens []string
}

func buildByteCodec() [256]rune {
	var enc [256]rune
	for b := 0; b < 256; b++ { enc[b] = rune(b) } 
	return enc
}

func (t *Tokenizer) encode(text string) []int {
	var ids []int
	remaining := text
	for remaining != "" {
		matched := false
		for _, st := range t.specialTokens {
			if strings.HasPrefix(remaining, st) {
				if id, ok := t.vocab[st]; ok {
					ids = append(ids, id)
					remaining = remaining[len(st):]
					matched = true
					break
				}
			}
		}
		if matched { continue }

		// Simplified scanner (no regexp)
		word := ""
		if len(remaining) > 0 {
			word = remaining[:1] 
			remaining = remaining[1:]
		}

		for _, b := range []byte(word) {
			piece := string(t.byteEncoder[b])
			if id, ok := t.vocab[piece]; ok {
				ids = append(ids, id)
			}
		}
	}
	return ids
}

var instance *Tokenizer

func jsLoad(_ js.Value, args []js.Value) any {
	raw := make([]byte, args[0].Get("byteLength").Int())
	js.CopyBytesToGo(raw, js.Global().Get("Uint8Array").New(args[0]))
	
	c := &cur{d: raw, p: 8} 
	_ = c.u64() 
	nKV := c.u64()

	vocab := make(map[string]int)
	var revVocab []string
	merges := make(map[[2]string]int)

	for i := uint64(0); i < nKV; i++ {
		key := c.str()
		val := c.readVal(c.u32())
		if key == "tokenizer.ggml.tokens" {
			arr := val.([]any)
			revVocab = make([]string, len(arr))
			for idx, v := range arr {
				s := v.(string)
				vocab[s] = idx
				revVocab[idx] = s
			}
		}
		if key == "tokenizer.ggml.merges" {
			arr := val.([]any)
			for rank, v := range arr {
				s := v.(string)
				parts := strings.Split(s, " ")
				if len(parts) == 2 { merges[[2]string{parts[0], parts[1]}] = rank }
			}
		}
	}

	instance = &Tokenizer{
		vocab: vocab, revVocab: revVocab, merges: merges,
		byteEncoder: buildByteCodec(),
		specialTokens: []string{"<|im_start|>", "<|im_end|>", "<|endoftext|>"},
	}
	return nil
}

func jsEncode(_ js.Value, args []js.Value) any {
	if instance == nil { return nil }
	ids := instance.encode(args[0].String())
	dst := js.Global().Get("Uint32Array").New(len(ids))
	for i, id := range ids { dst.SetIndex(i, id) }
	return dst
}

func main() {
	js.Global().Set("tokenizer", js.ValueOf(map[string]any{
		"load":   js.FuncOf(jsLoad),
		"encode": js.FuncOf(jsEncode),
	}))
	select {}
}
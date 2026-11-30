# Prior-art review: EXPLAINER-ATTENTION-001

Reviewed 2026-11-28. All quotes below were read in the primary source (arXiv PDF text, transformer-circuits.pub HTML, ACL Anthology). "Paper says" means stated in the source. "Our reading" means my interpretation. Unverified points are marked **[unverified]**. Items 8 and 9 were added 2026-11-30, read in the OpenAI PDF and on the arXiv abstract page.

## 1. Vaswani et al. 2017
Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin. "Attention Is All You Need." NeurIPS 2017. https://arxiv.org/abs/1706.03762

- Paper says (Sec. 3.2): "An attention function can be described as mapping a query and a set of key-value pairs to an output … The output is computed as a weighted sum" of the values. Sec. 3.2.1 defines Attention(Q,K,V) = softmax(QKᵀ/√d_k)V: "We compute the dot products of the query with all keys, divide each by √d_k, and apply a softmax function to obtain the weights on the values."
- Relation: **consistent**. This is the standard origin of the Q, K, V roles. The paper says nothing about interpreting heads.

## 2. Elhage et al. 2021, "A Mathematical Framework for Transformer Circuits"
Elhage, Nanda, Olsson, Henighan, Joseph, Mann, Askell, Bai, Chen, Conerly, DasSarma, Drain, Ganguli, Hatfield-Dodds, Hernandez, Jones, Kernion, Lovitt, Ndousse, Amodei, Brown, Clark, Kaplan, McCandlish, Olah. Transformer Circuits Thread, 2021. https://transformer-circuits.pub/2021/framework/index.html

- Paper says (Summary of Results): "Attention heads can be understood as having two largely independent computations: a QK ('query-key') circuit which computes the attention pattern, and an OV ('output-value') circuit which computes how each token affects the output if attended to."
- Paper says (Three Kinds of Composition): "K-Composition: W_K reads in a subspace affected by a previous head … Q- and K-Composition both affect the attention pattern … V-Composition … affects what information an att[ention head moves]."
- Paper says (Induction Heads): "The minimal way to create an induction head is to use K-composition with a previous token head to shift the key vector forward one token."
- Relation: the value transplant (OV side changes the output, QK side untouched) is a direct causal demonstration of the QK/OV split, so it is **consistent** with and **extends** this work. The framework derives the split from weights and does not do this intervention. The L4H11 result **differs from the minimal single-previous-token-head picture**. Our reading: GPT-2 has more than one previous-token head (see item 4), so removing L4H11 alone may be compensated. That is a hypothesis we have not tested.

## 3. Olsson et al. 2022, "In-context Learning and Induction Heads"
Olsson, Elhage, Nanda, Joseph, DasSarma, Henighan, Mann, Askell, Bai, Chen, Conerly, Drain, Ganguli, Hatfield-Dodds, Hernandez, Johnston, Jones, Kernion, Lovitt, Ndousse, Amodei, Brown, Clark, Kaplan, McCandlish, Olah. Transformer Circuits Thread, 2022. https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html (arXiv:2209.11895)

- Definition (Key Concepts): "Prefix matching: The head attends back to previous tokens that were followed by the current and/or recent tokens." "Copying: The head's output increases the logit corresponding to the attended-to token." "induction heads are any heads that empirically increase the likelihood of [B] given [A][B]...[A] when shown a repeated sequence of completely random tokens."
- Scores (Appendix, head activation evaluators): prefix matching uses "a sequence of 25 random tokens … Repeat this sequence 4 times and prepend a 'start of sequence' token … The prefix matching score is the average of all attention pattern entries attending from a given token back to the tokens that preceded the same token in earlier repeats." The copying score is the head's direct-path logit effect, scaled to −1..1. The previous-token score is the "average of … entries attending from token i to token i-1", but measured on training-distribution text, not random tokens.
- Mechanism (Argument 6): "Prefix matching is implemented with K-composition (and to a lesser extent Q-composition) in the QK … Circuit."
- Relation: our repeated-random-token score follows this test, so it is **consistent**. Before quoting our numbers next to theirs, check that our sequence length, repeat count and BOS handling match theirs. If they differ, say "Olsson-style", not "Olsson's score". Their models are Anthropic's, not GPT-2.

## 4. Published GPT-2 small head indices
Notation in all sources below is `layer.head`, 0-indexed (layers 0–11, heads 0–11). The IOI paper's Algorithm 2 loops "for j = 0 to H" and uses heads such as 0.1 and 11.10. Our `L5H5` is the same as their `5.5`.

**Wang, Variengien, Conmy, Shlegeris, Steinhardt. "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small." ICLR 2023. https://arxiv.org/abs/2211.00593** (read v1; appendix letters may differ in later versions)
- Fig. 2 table: Previous Token Heads "2.2 4.11"; Induction Heads "5.5 6.9 (5.8 5.9)". 5.8 and 5.9 are "fuzzy" induction heads.
- Appendix H (random tokens): "4.11 and 2.2 are the two heads with the highest previous token score on sequences of random tokens." Also: "5.5 and 6.9 are among the 5 heads with the highest induction score."
- Appendix I: path patching into induction heads' keys at S1+1 identified "4.11 and 2.2".
- Fig. 17 x-axis includes 5.1, 7.10 and 7.2, and its legend has "Other induction heads". **[unverified]** I could not tell from the extracted text which of these the figure marks as induction heads.

**Kissane, Krzyzanowski, Bloom, Conmy, Nanda. "Interpreting Attention Layer Outputs with Sparse Autoencoders." arXiv:2406.17759, 2024.**
- Sec. 4.2: "GPT-2 Small … has two induction heads in layer 5 (heads 5.1 and 5.5)". 5.1 is "long prefix" and 5.5 "primarily does short prefix induction". They call induction heads "seemingly redundant".

**Krzyzanowski, Kissane, Conmy, Nanda. "We Inspected Every Head In GPT-2 Small using SAEs So You Don't Have To." LessWrong/Alignment Forum, 6 Mar 2024. https://www.alignmentforum.org/posts/xmegeW5mqiBsvoaim** (blog post, not peer reviewed; read through a summarising fetch)
- The per-head table lists 5.1 "Long prefix Induction head", 5.5, 6.9 and 7.10 as "Induction head", 7.2 "Non-standard induction", and 4.11 as a previous-token head. 5.6 is also listed as a previous-token candidate.

Relation: all six of our heads **match published indices**. L5H5 and L6H9 are the canonical IOI pair, and L4H11 is the top previous-token head in IOI. L5H1, L7H10 and L7H2 are published in the SAE work.

## 5. Attention-as-explanation debate
- Jain & Wallace. "Attention is not Explanation." NAACL-HLT 2019, pp. 3543–3556. https://aclanthology.org/N19-1357/ The abstract asks whether attention weights explain predictions: "We find that they largely do not", and "standard attention modules do not provide meaningful explanations."
- Wiegreffe & Pinter. "Attention is not not Explanation." EMNLP-IJCNLP 2019, pp. 11–20. https://aclanthology.org/D19-1002/ They argue the answer depends on how explanation is defined and that "prior work does not disprove the usefulness of attention mechanisms for explainability."
- Relation: **not addressed directly**. Both papers study RNN-attention classifiers, not transformer heads. Our reading: our experiments are an instance of the point both papers raise. Attention weights alone don't show causal role, which is why we intervene on V and K.

## 6. Interventions that separate the attention pattern from its output
- **IOI path patching** (Wang et al. 2022, Sec. 3.1 and App. B). The receivers can be the "keys, queries or values of attention heads". Sec. 3.3: "We next trace the information flow back through the queries, keys, and values of the S-Inhibition Heads … We found the values were the most important." App. I patches "Induction Heads keys at the S1+1 position".
- **Heimersheim & Nanda. "How to use and interpret activation patching." arXiv:2404.15255, 2024.** Sec. 2.2 covers patching granularity at "[layer, head, position]" and path patching. They also discuss backup heads as "OR-gates" (Sec. 3.2).
- **Geva, Bastings, Filippova, Globerson. "Dissecting Recall of Factual Associations in Auto-Regressive Language Models." EMNLP 2023. https://arxiv.org/abs/2304.14767** "Attention Knockout": "We block x_r from attending to x_c … by updating the attention weights" to −∞. This intervenes on the pattern, not the values.
- Relation: patching per-head values or keys at a given position is **established practice** (IOI path patching; TransformerLens `hook_v`/`hook_k` **[unverified, from my knowledge, not read]**). I found no source doing our exact variant: transplanting a donor token's value vector at the source position of several induction heads and reading the redirected prediction. Present it as an application of activation patching on V, not as a new method.

## 7. Distributed or redundant heads
- IOI Sec. 3.4: "Each type of head in our circuit has many copies, suggesting that the model implements redundant behavior." When all Name Movers were knocked out, "the circuit still worked (only 5% drop in logit difference)". This led to the "Backup Name Mover Heads".
- McGrath, Rahtz, Kramár, Mikulik, Legg. "The Hydra Effect: Emergent Self-repair in Language Model Computations." arXiv:2307.15771, 2023. The abstract says "ablations of one attention layer of a language model cause another layer to compensate". The model is Chinchilla 7B (Sec. 2.1), not GPT-2, and the unit is layers, not induction heads.
- Kissane et al. 2024 call GPT-2's induction heads "seemingly redundant".
- Relation: our 5-heads-yes, 1-head-no result is **consistent** with the redundancy findings and **extends** them to a value-transplant on induction heads. Our reading: our single-head result is a sufficiency test, while the backup-head findings come from ablation. The likely explanation is that 4 clean heads outvote 1 patched head, not self-repair. Don't call it the Hydra effect on screen.

## 8. Radford et al. 2019, GPT-2
Radford, Wu, Child, Luan, Amodei, Sutskever. "Language Models are Unsupervised Multitask Learners." OpenAI technical report, 2019 (released with OpenAI's post of 14 February 2019). https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf

- Paper says (Abstract): "Our largest model, GPT-2, is a 1.5B parameter Transformer that achieves state of the art results on 7 out of 8 tested language modeling datasets in a zero-shot setting but still underfits WebText."
- Paper says (Table 2, "Architecture hyperparameters for the 4 model sizes"): the smallest is 117M parameters, 12 layers, d_model 768. Sec. 3: "The smallest model is equivalent to the original GPT."
- Relation: this is the source of the model E2–E4 and panel 04 run (GPT-2 small, the 12-layer, 768-wide model). Our reading: the paper counts it as 117M parameters; the released checkpoint is usually quoted as 124M. Use "GPT-2 small", not a parameter count, on screen unless the count is sourced.

## 9. Eldan & Li 2023, TinyStories
Eldan, Li. "TinyStories: How Small Can Language Models Be and Still Speak Coherent English?" arXiv:2305.07759, 2023 (v1 12 May 2023, v2 24 May 2023). https://arxiv.org/abs/2305.07759. Dataset: https://huggingface.co/datasets/roneneldan/TinyStories (the card's licence: CDLA-Sharing-1.0).

- Paper says (Abstract): "Language models (LMs) are powerful tools for natural language processing, but they often struggle to produce coherent and fluent text when they are small." It describes TinyStories as "a synthetic dataset of short stories".
- Relation: the data every Q-LM model in this study was learned from (panel 03's lift table, panel 05's checkpoint) and the dev sentences in `data/qlm-bc-dev-select.txt`. Credit it, with its licence, wherever Q-LM's outputs are shown (`data/NOTICE.md`).

## What we must credit on screen
1. Vaswani et al. 2017: Q/K/V and scaled dot-product attention.
2. Elhage et al. 2021: the QK vs OV split, K-composition, previous-token + induction circuit.
3. Olsson et al. 2022: the induction-head definition and the repeated-random-token test.
4. Wang et al. 2022 (IOI): GPT-2 heads 5.5, 6.9 and 4.11 (and 2.2), path patching of keys and values, backup heads/redundancy.
5. Kissane/Krzyzanowski et al. 2024: 5.1, 7.10 and 7.2 as induction heads.
6. Heimersheim & Nanda 2024 (and Vig et al. 2020 causal mediation, cited there): activation patching as the method behind our transplant.
7. Radford et al. 2019: GPT-2, the model panel 04 and E2–E4 run.
8. Eldan & Li 2023: TinyStories, the data Q-LM learned from (CDLA-Sharing-1.0).
9. Optionally Jain & Wallace / Wiegreffe & Pinter 2019 and the Hydra effect, only if the video says "attention is not explanation" or "self-repair".

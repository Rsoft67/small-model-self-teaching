# Can a small model teach itself?

A small language model turns a spoken request into a call:

`wake me at nine am on friday` → `alarm_set | time: nine am | date: friday`

It learns from 400 labelled requests. Then it answers 4,000 requests without labels, and learns from its own answers.
**Which of its own answers should it keep, and what does it cost?**

## Result

Mean of 3 random starts, 1,000 real test requests, after two rounds of self-teaching.
An answer is right when the action and every field are right.
The model is "sure" when 8 sampled answers are all the same.

| The model learns from | Right | Sure and wrong |
|---|---|---|
| the 400 labels only | 42.3 % | 14.6 % |
| + all its own answers | 43.8 % | 18.9 % |
| + its answers that are possible | 46.3 % | 20.4 % |
| + its answers when all votes agree | 48.4 % | 23.8 % |
| + its answers when both hold | 48.7 % | 22.3 % |
| + the 4,000 true answers (upper bound) | 65.0 % | 8.8 % |

- Choosing matters. Learning from everything gives 1.5 points, choosing gives about 6.
- The price is hidden in the second column: **the model becomes sure of more mistakes**, from 15 to 22 requests out of 100.
  For an assistant that acts alone when it is sure, self-teaching makes it better on average and less safe.
- Agreement alone cannot remove these mistakes. Even when all 8 votes agree, about a third of the answers it keeps are wrong.
- Checking that an answer is *possible* (the action exists, accepts these fields, and every value is copied from the request) needs no label,
  but it helps little: three wrong answers out of four are possible ones.
- The second round adds almost nothing (48.4 % to 48.7 % for the best rule).

## Limits

One model (135 million parameters), one language, one task, 3 random starts. "Both hold" and "all votes agree" are too close to rank.
The training length was fixed once and not tuned for each rule. The gap to true answers may change with a larger model.

## Run

```
pip install torch tokenizers safetensors pytest
python get_data.py
python -m pytest
python trial.py        # about 2 h 20 on an RTX 2060 (6 GB)
```

`model.py` is the network in plain PyTorch (training step and sampling with a cache), `choose.py` the rules, `trial.py` the comparison.
All figures are in `results.json`.

## Sources

- Requests: MASSIVE 1.1 (Amazon), CC BY 4.0, built on SLURP (Bastianelli et al., 2020), CC BY 4.0.
- Model: SmolLM2-135M (Hugging Face), Apache 2.0.

Data and weights are downloaded, not republished here.

# third_party original packages

Cloned for Docker bake-offs against MOEX (not vendored into git history).

| Package | Repo | Role |
|---------|------|------|
| Causal-DFM | https://github.com/bjtu-yzh/Causal-DFM | KDD'26 diffusion factor model |
| Kronos | https://github.com/Shiyu-Coder/Kronos | AAAI'26 K-line foundation model |
| MASTER | https://github.com/SJTU-DMTai/MASTER | AAAI'24 market-guided stock Transformer |
| KiT | https://github.com/Luciferbobo/KiT | K-line diffusion Transformer FM |
| FinRL | https://github.com/AI4Finance-Foundation/FinRL | classic FinRL |
| FinRL-Trading | https://github.com/AI4Finance-Foundation/FinRL-Trading | FinRL-X / production stack |
| FinCast | https://github.com/vincent05r/FinCast-fts | CIKM'25 finance TSFM |
| AlphaFin-StockGPT | https://github.com/AlphaFin-proj/AlphaFin | StockGPT / AlphaFin |
| VARDiff | https://github.com/AppliedAI-Lab/VARDiff | vision-retrieval diffusion |
| DiffVT | https://github.com/SoraKsgn/DiffVT | volatility Transformer + diffusion |

Clone (host):

```powershell
# already under third_party/; re-clone with:
git clone --depth 1 <url> third_party/<name>
```

Bake-off:

```bash
docker run --rm --gpus all \
  -v "$PWD:/app" -w /app -e PYTHONPATH=/app \
  traider:latest bash -lc \
  'pip install -q transformers huggingface_hub einops safetensors && \
   python -u scripts/run_original_moex_bakeoff.py --out logs/original_packages --tickers 10'
```

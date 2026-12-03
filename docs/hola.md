\home\diego\.gemini\antigravity\brain\a3450364-9d2b-4f36-bd64-da07aa171137\ssr_walkthrough.md

source /home/diego/MIA/TAMI-template/venv/bin/activate

# Entrenament SSR complet (150 èpoques, ~12-15 minuts)
python -m src.train +experiment=ssr_cave_cnn nickname=baseline_ssr

# Exemple variant pèrdua o optimitzador des de terminal
python -m src.train +experiment=ssr_cave_cnn loss=l1 optimizer=adam optimizer.lr=1e-4 nickname=ssr_l1_adam

# Avaluació final en test (substitueix YYYY-MM-DD per la data)
python -m src.test logs/CAVE/x1/YYYY-MM-DD/SSRNet/baseline_ssr
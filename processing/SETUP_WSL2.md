# One-time setup: WSL2 + processing environment (~15-20 min)

Your Python download keeps running in its own PowerShell window the whole time. None of this touches it.

## 1. Install WSL2 (PowerShell **as Administrator**)

```powershell
wsl --install -d Ubuntu
```

Restart if Windows asks. Ubuntu then opens and asks for a Linux username and password (anything; you'll use the password for `sudo`).

If `wsl --install` says WSL is already installed, just run `wsl -d Ubuntu`.

Optional: WSL uses all your cores by default but only half your RAM. To give it more, create `C:\Users\Owner\.wslconfig` with:

```
[wsl2]
memory=12GB
```

then run `wsl --shutdown` in PowerShell and reopen Ubuntu.

## 2. Install micromamba and the environment (inside Ubuntu)

```bash
sudo apt-get update && sudo apt-get install -y curl bzip2
"${SHELL}" <(curl -L micro.mamba.pm/install.sh)      # accept the defaults
source ~/.bashrc
cd "/mnt/c/Users/Owner/Documents/Surg docs/CF_Math"
micromamba create -y -f processing/environment.yml  # R + DADA2 + cutadapt, ~5-10 min
micromamba activate cf16s
Rscript -e 'library(dada2); cat("dada2", as.character(packageVersion("dada2")), "\n")'
cutadapt --version
```

## 3. Start the pipeline

```bash
cd "/mnt/c/Users/Owner/Documents/Surg docs/CF_Math"
micromamba activate cf16s
bash processing/run_pipeline.sh --wait 2>&1 | tee processing/pipeline.log
```

`--wait` processes the three finished datasets now, then checks every 5 minutes for the Swiss
download to finish and processes it automatically. You can close the laptop lid only if sleep is
disabled; otherwise leave it on and plugged in.

Re-running is safe: every finished step leaves a `.done` marker and is skipped.

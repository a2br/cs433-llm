# Running on Kuma

We commit on our laptops and push to GitHub. Kuma only pulls, through a read-only deploy key.
Never put personal GitHub credentials, `gh` logins or SSH agent forwarding on Kuma.

| What | Where |
|---|---|
| Code (main clone) | `~/cs433-llm` on Kuma |
| Per-job code checkouts | `~/wt/<commit>` (one per submitted commit) |
| Data, tokenizer, checkpoints | `/scratch/$USER/nanochat` (`NANOCHAT_BASE_DIR`). **Files older than 30 days are deleted.** |
| Logs | `~/cs433-llm/logs/<name>-<jobid>.out` |
| Results JSON + status | `~/cs433-llm/results/<jobid>/`, copied to `kuma-results/<jobid>/` on your laptop |
| Shared with the team | `/work/cs-433/ghost-summoners/` (keeper checkpoints, prepared data, results; debierre, yqian, gfischer by ACL) |

Limits (checked 2026-11-28): 24 h per job, 4 GPUs per user at once, L40S with 45 GB usable.
The baseline takes ~3–3.5 h on one L40S (estimate; the A100 figure is 1.7 h).

## One-time setup

On your laptop, in `~/.ssh/config`:

```
Host kuma
  HostName kuma.hpc.epfl.ch
  User <gaspar>
  ControlMaster auto
  ControlPath ~/.ssh/cm-%r@%h:%p
  ControlPersist 8h
```

On Kuma:

```bash
ssh-keygen -t ed25519 -N "" -f ~/.ssh/cs433_deploy -C "kuma-$USER-cs433-deploy"
cat ~/.ssh/cs433_deploy.pub    # the repo owner adds it: GitHub > Settings > Deploy keys, write access OFF
```

Then add to `~/.ssh/config` on Kuma:

```
Host github.com
  User git
  IdentityFile ~/.ssh/cs433_deploy
  IdentitiesOnly yes
  ForwardAgent no
```

```bash
ssh -T git@github.com                       # "successfully authenticated"
git clone git@github.com:a2br/cs433-llm.git ~/cs433-llm
cd ~/cs433-llm && uv sync --extra gpu       # ~1 min, ~14 GB in your home
.venv/bin/wandb login                       # your own key; set WANDB_ENTITY to the team in your submits
```

## Submit, monitor, cancel (from your laptop)

```bash
tools/kuma-submit TAG=v0 WANDB_RUN=v0-baseline                    # pushes, then sbatch on that exact commit
tools/kuma-submit --time 01:00:00 SKIP_PRETRAIN=1 TAG=v0 SFT_TAG=sft-v1-a1
tools/kuma-submit --runner runs/experiment.sh --dry-run TAG=x     # show what would run
tools/kuma-fetch                     # state of your last job + log/results copied so far
tools/kuma-fetch --wait 5110001      # wait for the end, copy everything, print the scores
ssh kuma squeue --me
ssh kuma tail -f cs433-llm/logs/<name>-<jobid>.out
ssh kuma scancel <jobid>
```

`kuma-submit` refuses uncommitted changes and logs every submission (commit, vars) to `kuma-results/submissions.tsv`.
By hand on Kuma: `cd ~/cs433-llm && git pull && mkdir -p logs && TAG=... sbatch runs/kuma.sbatch`.

## Resume after a timeout

Only pretraining can resume, and only from a checkpoint saved with `--save-every N`:

```bash
ssh kuma ls /scratch/\$USER/nanochat/base_checkpoints/<tag>/     # last saved step
tools/kuma-submit --runner runs/experiment.sh TAG=<tag> RESUME_STEP=<step>
```

(`runs/baseline.sh` saves only at the end, so give it enough `--time`.)

## Keep checkpoints off /scratch

```bash
ssh kuma 'mkdir -p /work/cs-433/<team>/ckpt && rsync -a /scratch/$USER/nanochat/chatsft_checkpoints/<tag> /work/cs-433/<team>/ckpt/'
```

`/work/cs-433` belongs to `hpc-courses-cs-433`, i.e. the whole course: never open a team folder with group permissions. Whoever creates it keeps it private and adds the teammates by ACL:

```bash
ssh kuma 'mkdir -p /work/cs-433/<team> && chmod 2700 /work/cs-433/<team> && setfacl -m u:<a>:rwx,u:<b>:rwx -m d:u:<a>:rwx,d:u:<b>:rwx /work/cs-433/<team>'
```

Our folder is `/work/cs-433/ghost-summoners`. `rsync -a` keeps the source modes, which can zero the ACL mask (teammates then see `#effective:---`): after copying, run `setfacl -R -m m::rwx /work/cs-433/ghost-summoners/<copied dir>`.

## Out of GPU memory

Lower `--device-batch-size` from 32 to 16 (then 8). The effective batch (`--batch-size`) and the FLOPs stay the same;
only gradient accumulation changes. Most likely on d14 and larger.

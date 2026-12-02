#!/usr/bin/env bash
# Runs the whole evaluation, start to finish.
#
#   bash evaluation/run_all.sh --dry-run                 # show the plan and the time estimate, change nothing
#   bash evaluation/run_all.sh --background              # everything, detached, log in evaluation/results/logs/
#   bash evaluation/run_all.sh --stages check,pilot      # only these stages
#   bash evaluation/run_all.sh --skip-gemini             # leave out the two Gemini systems (daily quota is small)
#
# Stages, in order:  check  pilot  main  ablation  analyze  sheets
#   check     question bank (built if missing, validated), memory and swap, running web apps, LM Studio (server started, writer loaded)
#   pilot     5 questions per category for the main systems, then a GATE: if a system produced mostly errors the run stops here, not after hours
#   main      the main comparison on all 180 questions (writer alone, Gemini alone, plain RAG, plain CRAG, CRAG with guards, with GPT-OSS, with Gemini)
#   ablation  the full system with one guard switched off at a time (on the categories where it can matter)
#   analyze   tables, intervals and tests -> evaluation/results/summary.md
#   sheets    blinded grading sheets for the human raters -> evaluation/grading/
#
# Safe to stop and start again (power cut, Ctrl-C): every answer is saved as it is written and finished questions are skipped.
# Read evaluation/README.md first (what is compared and why) and review the question keys BEFORE the long run: the numbers are only as good as the keys.
#
# Options
#   --stages a,b,c        default: check,pilot,main,ablation,analyze,sheets
#   --systems a,b,c       main-stage systems (default: writer_alone,gemini_alone,plain_rag,crag_plain,crag_guards,crag_gptoss,crag_gemini)
#   --skip-gemini         remove gemini_alone and crag_gemini
#   --ablation-backend X  gpt-oss (default) | gemini | auto | off
#   --stop-apps           stop the web apps (python app.py) of this project without asking
#   --force               go on even if memory is low or web apps are running
#   --no-lmstudio         do not touch LM Studio (only for runs of gemini_alone / gptoss_alone)
#   --raters N            number of grading sheets (default 2)       --per-category N   questions per category in the sheets (default 12)
#   --background          detach and keep running after the terminal closes; prints the log file
#   --dry-run             print the plan, run nothing
#   -h | --help
set -u -o pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"      # .../bangla-cl-crag/evaluation
ROOT="$(dirname "$HERE")"                                  # .../bangla-cl-crag
PROJECT="$(dirname "$ROOT")"                               # .../FYDP
PY="${PY:-$PROJECT/.venv/bin/python}"
LMS="${LMS:-$HOME/.lmstudio/bin/lms}"
LOGDIR="$HERE/results/logs"
ORIG_ARGS=("$@")

STAGES="check,pilot,main,ablation,analyze,sheets"
SYSTEMS="writer_alone,gemini_alone,plain_rag,crag_plain,crag_guards,crag_gptoss,crag_gemini"
SKIP_GEMINI=0; ABL_BACKEND="gpt-oss"; STOP_APPS=0; FORCE=0; NO_LMSTUDIO=0; RATERS=2; PER_CAT=12; BACKGROUND=0; DRY=0

usage() { sed -n '2,36p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
  case "$1" in
    --stages) STAGES="$2"; shift 2 ;;
    --systems) SYSTEMS="$2"; shift 2 ;;
    --skip-gemini) SKIP_GEMINI=1; shift ;;
    --ablation-backend) ABL_BACKEND="$2"; shift 2 ;;
    --stop-apps) STOP_APPS=1; shift ;;
    --force) FORCE=1; shift ;;
    --no-lmstudio) NO_LMSTUDIO=1; shift ;;
    --raters) RATERS="$2"; shift 2 ;;
    --per-category) PER_CAT="$2"; shift 2 ;;
    --background) BACKGROUND=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1"; usage; exit 2 ;;
  esac
done
if [ "$SKIP_GEMINI" = 1 ]; then
  SYSTEMS="$(echo "$SYSTEMS" | tr ',' '\n' | grep -v -E '^(gemini_alone|crag_gemini)$' | paste -sd, -)"
fi

# ---- detach: run again in the background, immune to the terminal closing
if [ "$BACKGROUND" = 1 ] && [ -z "${RUN_ALL_CHILD:-}" ]; then
  mkdir -p "$LOGDIR"; LOG="$LOGDIR/run_$(date +%Y%m%d_%H%M%S).log"
  FILTERED=(); for a in "${ORIG_ARGS[@]}"; do [ "$a" != "--background" ] && FILTERED+=("$a"); done
  RUN_ALL_CHILD=1 setsid nohup bash "${BASH_SOURCE[0]}" "${FILTERED[@]}" > "$LOG" 2>&1 < /dev/null &
  echo "started in the background (pid $!). Follow it with:  tail -f $LOG"
  echo "If the machine restarts, run the same command again: finished answers are kept."
  exit 0
fi

mkdir -p "$LOGDIR"
INHIBIT=(); command -v systemd-inhibit >/dev/null 2>&1 && INHIBIT=(systemd-inhibit --what=idle:sleep --who=bangla-eval --why="evaluation is running")
FAILED=(); T_ALL=$(date +%s)
say() { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
has_stage() { case ",$STAGES," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
run() {                                    # run a command (or just print it in a dry run), through the sleep inhibitor
  if [ "$DRY" = 1 ]; then echo "   would run: $*"; return 0; fi
  "${INHIBIT[@]}" "$@"
}
stage_failed() { FAILED+=("$1"); say "STAGE FAILED: $1"; }
PYEVAL=("$PY" "$HERE/run_eval.py")

# ------------------------------------------------------------------------------------------------------------------------------ check
stage_check() {
  say "STAGE check"
  [ -x "$PY" ] || { echo "python not found: $PY (set PY=...)"; return 1; }
  [ -s "$HERE/data/questions.jsonl" ] || { say "building the question bank"; run "$PY" "$HERE/data/build_questions.py" || return 1; }
  run "$PY" "$HERE/check_questions.py" || return 1

  # memory: the pipeline loads the index and the reranker; a full swap means the system may kill LM Studio
  local avail_kb swap_free_kb avail_gb swap_gb
  avail_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo); swap_free_kb=$(awk '/SwapFree/ {print $2}' /proc/meminfo)
  avail_gb=$(awk -v k="$avail_kb" 'BEGIN{printf "%.1f", k/1048576}'); swap_gb=$(awk -v k="$swap_free_kb" 'BEGIN{printf "%.1f", k/1048576}')
  echo "memory available: ${avail_gb} GB   swap free: ${swap_gb} GB"
  if [ "$avail_kb" -lt 2621440 ] && [ "$FORCE" != 1 ]; then
    echo "less than 2.5 GB of memory available: close programs (browser tabs, VS Code windows) or use --force"; [ "$DRY" = 1 ] || return 1
  elif [ "$avail_kb" -lt 4194304 ]; then
    echo "WARNING: less than 4 GB available; the reranker and the index need about 3 GB. Close other programs if the run is killed."
  fi

  # web apps of this project hold their own copy of the index and the reranker
  local pids; pids=$(pgrep -f "$PROJECT/.venv/bin/python app.py" || true)
  if [ -n "$pids" ]; then
    echo "web app processes of this project are running: $(echo "$pids" | tr '\n' ' ')"
    if [ "$STOP_APPS" = 1 ]; then
      say "stopping them"; [ "$DRY" = 1 ] || { for p in $pids; do kill "$p" 2>/dev/null; done; sleep 3; }
    elif [ -t 0 ] && [ "$DRY" != 1 ]; then
      read -r -p "stop them now to free memory? [y/N] " ans
      case "$ans" in y|Y|yes) for p in $pids; do kill "$p" 2>/dev/null; done; sleep 3 ;; *) echo "kept running (memory may run short)";; esac
    elif [ "$FORCE" != 1 ] && [ "$DRY" != 1 ]; then
      echo "not stopping them without permission: use --stop-apps, or --force to go on with them running"; return 1
    fi
  fi

  # LM Studio: the writer must be loaded for every system except the API-only ones
  if [ "$NO_LMSTUDIO" = 1 ]; then echo "--no-lmstudio: not touching LM Studio"; return 0; fi
  if [ -x "$LMS" ]; then
    if "$LMS" ps 2>/dev/null | grep -q fydp-stage2-qwen3; then
      echo "LM Studio: fydp-stage2-qwen3 is loaded"
    else
      say "loading the writer in LM Studio"
      run "$LMS" server start --port 1234 || true
      run "$LMS" load fydp-stage2-qwen3 --identifier fydp-stage2-qwen3 --context-length 4096 --gpu max -y || { echo "could not load the writer: check LM Studio"; [ "$DRY" = 1 ] || return 1; }
    fi
  else
    echo "lms command not found ($LMS): make sure LM Studio runs, the server is on port 1234 and fydp-stage2-qwen3 is loaded"
  fi
  run "${PYEVAL[@]}" --list || true
  return 0
}

# ------------------------------------------------------------------------------------------------------------------------------ the rest
stage_pilot() {
  say "STAGE pilot (5 questions per category; results in results/pilot/)"
  run "${PYEVAL[@]}" --systems "$SYSTEMS" --pilot --ablation-backend "$ABL_BACKEND" || return 1
  [ "$DRY" = 1 ] && return 0
  "$PY" "$HERE/analyze.py" --results "$HERE/results/pilot" >/dev/null 2>&1 || true      # a quick look: results/pilot/summary.md
  "$PY" "$HERE/pilot_gate.py" "$HERE/results/pilot" && return 0
  # some system failed: an API-based one is dropped (it can be run later); a local one means the setup is broken
  local failed s hard=0 keep=""
  failed="$(cat "$HERE/results/pilot/FAILED_SYSTEMS" 2>/dev/null)"
  for s in $(echo "$SYSTEMS" | tr ',' ' '); do
    case ",$failed," in
      *",$s,"*) case "$s" in
                  gemini_alone|gptoss_alone|crag_gemini|crag_gptoss|crag_auto) echo "WARNING: dropping $s from this run (the API did not work in the pilot; run it later with --systems $s)" ;;
                  *) hard=1; echo "a local system failed in the pilot: $s" ;;
                esac ;;
      *) keep="${keep:+$keep,}$s" ;;
    esac
  done
  [ "$hard" = 1 ] && return 1
  SYSTEMS="$keep"; echo "continuing with: $SYSTEMS"
  return 0
}
stage_main()     { say "STAGE main (all questions; this is the long part)"; run "${PYEVAL[@]}" --systems "$SYSTEMS" --ablation-backend "$ABL_BACKEND"; }
stage_ablation() { say "STAGE ablation (backend $ABL_BACKEND)"; run "${PYEVAL[@]}" --systems preset:ablation --ablation-backend "$ABL_BACKEND"; }
stage_analyze()  { say "STAGE analyze"; run "$PY" "$HERE/analyze.py" --ablation-backend "$ABL_BACKEND"; }
stage_sheets() {
  say "STAGE sheets (blinded grading sheets)"
  local list="" s
  for s in crag_plain crag_guards crag_gptoss gemini_alone writer_alone; do
    [ "$DRY" = 1 ] || [ -s "$HERE/results/$s.jsonl" ] && list="${list:+$list,}$s"
  done
  [ -n "$list" ] || { echo "no results to make sheets from"; return 1; }
  run "$PY" "$HERE/make_grading_sheet.py" --systems "$list" --per-category "$PER_CAT" --raters "$RATERS"
}

say "evaluation run | stages: $STAGES | systems: $SYSTEMS | ablation backend: $ABL_BACKEND | dry run: $DRY"
echo "log: $LOGDIR (when run with --background)   python: $PY"
if [ "$DRY" = 1 ]; then
  say "time estimate (run_eval --dry-run)"
  "${PYEVAL[@]}" --systems "$SYSTEMS" --ablation-backend "$ABL_BACKEND" --dry-run 2>&1 | tail -n 12 || true
  "${PYEVAL[@]}" --systems preset:ablation --ablation-backend "$ABL_BACKEND" --dry-run 2>&1 | tail -n 16 || true
fi

for st in check pilot main ablation analyze sheets; do
  has_stage "$st" || continue
  "stage_$st"; rc=$?
  if [ $rc -ne 0 ]; then
    stage_failed "$st"
    case "$st" in check|pilot) say "stopping: the long stages need a working setup"; break ;; esac     # the later stages can go on after a failure in these: check/pilot cannot
  fi
done

say "finished in $(( ($(date +%s) - T_ALL) / 60 )) min"
if [ ${#FAILED[@]} -gt 0 ]; then echo "stages that failed: ${FAILED[*]}"; exit 1; fi
echo "results: $HERE/results/summary.md   grading sheets: $HERE/grading/"
exit 0

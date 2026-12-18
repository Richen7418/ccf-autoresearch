# Zero-Token Alerts for Unattended Research

The user wants to save model tokens and get notified reliably without polling with LLM turns. Neither scheduled model turns nor shell cron with model calls are needed. Never use an alert helper or watcher to send chat replies, approve repairs, run an agent, type into another window, or email third parties (self-notification emails go **strictly** to the user's own pre-configured address in `~/.config/ccf-autoresearch/email.env`).

## A. Primary Channel: Controller-Side QQ Mail / SMTP Self-Notification (Linux Control Host)

Works 24/7 even when your Mac is asleep, locked, or offline. `research_daemon.py` automatically loads user-private SMTP settings from `~/.config/ccf-autoresearch/email.env` (chmod `600`, strictly outside the skill directory and all git repositories) via `scripts/notify_email.py`.

1. **Trigger Events (Default)**:
   - `needs_confirmation`: human review pauses (`Paused for user review`, `Repair stopped`, `GUARD BLOCKED`, `BLOCKED_*`, `REFRAME_ALERT`, `PAUSED_KILLED`, missing Critic verdict, runtime conflict).
   - `unexpected_stop`: infrastructure circuit breaker, failed Codex turn, `SIGTERM`, or unhandled daemon exception.
   - `deadline`: `--max-hours` wall-clock time budget reached (clean wrap-up summary).
   - `finished` applies when the wave limit or requested final review is complete, or the Builder explicitly reports mission completion with a verified nonempty report.
   - An empty Builder turn does not complete a wave. During authorized recovery a live daemon stays in `running`. A pre-dispatch hold (`BLOCKED_PRE_DISPATCH`) triggers `needs_confirmation` and preserves pending directives. A legacy clean exit that explicitly logged no registered runs while still `BUILDING` also requires confirmation before the deadline. An unexplained clean exit in that phase counts as `unexpected_stop`.
   *(Override per run via `--email-events <csv>` or opt out via `--no-email-notify`.)*
2. **Verify & Test on Your Linux Control Host** (never print or log `CCF_AR_SMTP_PASS`):
   ```bash
   python3 -B ~/.codex/skills/ccf-autoresearch/scripts/notify_email.py --check
   python3 -B ~/.codex/skills/ccf-autoresearch/scripts/notify_email.py --test
   ```
3. **Deduplication & Log Isolation**:
   - Sent `event_id`s are recorded atomically in `<PROJECT>/.autoresearch/runtime/email_alerts.json` (on NAS when running locally on the control host) to prevent duplicate emails.
   - Email helper logs use the `[ccf-autoresearch-email]` prefix so `check_attention.py`'s `[ccf-autoresearch-daemon]` parser is completely unaffected.
   - Delivery failures are logged and never abort or mutate a research run.
4. **Optional `SIGKILL` Backup Watcher on Control Host**:
   - Direct hooks inside `research_daemon.py` cover all normal pauses, completions, exceptions, and `SIGTERM` with 0-second latency. If you also want backup coverage against sudden `kill -9` / OOM-killer of the daemon process itself, you may optionally run `python3 -B scripts/notify_email.py --watch --project-dir "$PROJECT" --session "$SESSION" --until "$DEADLINE"` in a separate controller tmux window (shares `email_alerts.json` deduplication so normal exits never double-email).

## B. Optional Complement: Native Mac Desktop Watcher (`attention_mac.py`)

When launching from an awake Mac and you also want local macOS banners / dialog reminders that open the launching Codex thread:

1. Keep the daemon in the foreground of a uniquely named controller tmux session (letters, digits, underscores, hyphens). Append its stdout and stderr to `PROJECT/daemon.log`. Keep its original cutoff and independent research guards. Use its actual `deadline_epoch` in Unix seconds. For a duration-only budget use the start time plus the authorized duration. For wave-only runs with no wall-clock cutoff, use a bounded watch until the next agreed check or explicitly report that no time-bounded Mac watcher was installed.
2. On the Mac, use the current `CODEX_THREAD_ID` and the absolute controller-side project path. Keep the thread ID and alert configuration local. From the skill directory use these commands with the actual values:

```bash
python3 -B scripts/check_attention.py --project-dir "$PROJECT" --server "$CONTROLLER" --session "$SESSION"
python3 -B scripts/attention_mac.py start --project-dir "$PROJECT" --server "$CONTROLLER" --session "$SESSION" --until "$DEADLINE"
python3 -B scripts/attention_mac.py status --project-dir "$PROJECT" --server "$CONTROLLER"
```

3. Verify the launchd worker is running and has written a recent record with the correct thread, cutoff and a reachable controller. On resume, start again using the same project to replace only that watcher. If the same alert has just been reported in the launching chat, pass `--ack` with that exact `event_id`. Never suppress a new event. Retire only the superseded approval heartbeat for this project and chat. If installation fails, report the failure without silently using a token-consuming fallback.
4. The login-session worker makes a read-only SSH check approximately every 90 seconds on an awake, connected Mac. It asks macOS to display a local notification and open the launching chat for a confirmed pause or unexpected stop needing human intervention. On a locked Mac defer until unlock. Log notification status, link status and observed app foreground independently. Foreground does not verify the selected thread. Ask via a local dialog for acknowledgement, reopen or snooze. Acknowledgement silences this event only and grants no research approval. Recheck the same unresolved event after 10 minutes on snooze or timeout, or 3 minutes on delivery failure. Do not use process exit alone as a receipt. It does not call a model. A link opening is not a model response. A normal run, automatic repair, temporary disconnection, completion or deadline never wakes the chat. Completion or deadline ends the checker. Sleep, logout, app link handling and notification permissions can affect delivery. Recheck after login. Never promise a foreground window or a generated reply.
5. If cancelled or retired early, run `python3 -B scripts/attention_mac.py stop --project-dir "$PROJECT" --server "$CONTROLLER"`. Do not change a research job to repair an alert. Keep existing restrictions on diagnosis and scientific approval.

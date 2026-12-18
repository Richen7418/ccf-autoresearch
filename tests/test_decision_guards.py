import os
import smtplib
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import attention_mac as a
import check_attention as ca
import notify_email as ne
import research_daemon as d

SAMPLE = """Traceback (most recent call last):
  File "/repo/train.py", line 56, in fit_model
    if not res.success or err>1e-5 or not np.isfinite(err):raise RuntimeError('solver failure '+str((res.message,err)))
RuntimeError: solver failure ('CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH', 1.5512620571910018e-05)"""


class Guards(unittest.TestCase):
    def test_convex_fit(self):
        self.assertTrue(d.engineering_failure(SAMPLE))
        self.assertTrue(d.engineering_failure("NameError: helper"))
        for bad in [
            "OOM",
            "evaluation lock mismatch",
            "lineage overlap",
            "leakage",
            "loss=NaN",
            "RuntimeWarning: overflow",
            "Traceback: AssertionError",
        ]:
            self.assertFalse(d.engineering_failure(bad + "\n" + SAMPLE), bad)
        for old, new in [
            ("fit_model", "evaluate"),
            ("err>1e-5", "err>1e-3"),
            ("e-05", "e-02"),
            ("e-05", "e-06"),
            ("RELATIVE REDUCTION", "OTHER"),
            ("1.5512620571910018e-05", "nan"),
        ]:
            self.assertFalse(d.engineering_failure(SAMPLE.replace(old, new)), new)

    def test_ack(self):
        snap = {"status": "needs_confirmation", "event_id": "new"}
        cfg = {"session": "x", "thread": "x", "until": time.time() + 300}
        self.assertEqual(a.action(snap, "new"), "quiet")
        self.assertEqual(a.action(snap, "older"), "alert")
        self.assertEqual(a.action({"status": "running"}, None), "quiet")
        self.assertEqual(a.action({"status": "deadline"}, None), "finish")
        for answer, front, ok in [
            ("timeout", True, False),
            ("稍后提醒", True, False),
            ("打开会话", False, False),
            ("打开会话", True, True),
            ("已知晓", False, True),
            ("", False, False),
        ]:
            rec = {}
            with patch.object(a, "call", side_effect=[(0, ""), (0, answer)]), patch.object(
                a,
                "open_chat",
                return_value={"open_rc": 0 if front else 1, "app_front": front},
            ):
                self.assertEqual(a.alert(cfg, snap, rec, lambda: None), ok)
                self.assertEqual(rec["notification_rc"], 0)
                self.assertEqual(rec["app_front"], front)

    def test_notify_email_config_dedup_and_secret_masking(self):
        with tempfile.TemporaryDirectory() as td:
            env_path = os.path.join(td, "email.env")
            dedup_path = os.path.join(td, "email_alerts.json")
            with open(env_path, "w", encoding="utf-8") as fh:
                fh.write(
                    "CCF_AR_SMTP_HOST=smtp.qq.com\n"
                    "CCF_AR_SMTP_PORT=465\n"
                    "CCF_AR_SMTP_USER=123456@qq.com\n"
                    "CCF_AR_SMTP_PASS='supersecret16chr'\n"
                    "CCF_AR_NOTIFY_TO=123456@qq.com\n"
                )
            with patch.dict(os.environ, {}, clear=True):
                cfg = ne.load_email_config(env_file=env_path)
                self.assertTrue(cfg["configured"])
                self.assertEqual(cfg["port"], 465)
                self.assertEqual(cfg["user"], "123456@qq.com")
                self.assertEqual(cfg["password"], "supersecret16chr")
                self.assertEqual(
                    set(cfg["events"]),
                    {"needs_confirmation", "unexpected_stop", "finished", "deadline"},
                )

                fake_smtp = MagicMock()
                fake_ctx = MagicMock()
                fake_ctx.__enter__.return_value = fake_smtp
                with patch("notify_email.smtplib.SMTP_SSL", return_value=fake_ctx) as mock_ssl:
                    r1 = ne.send_alert(
                        category="needs_confirmation",
                        project_title="TestProj",
                        project_dir="/nas/proj",
                        reason="Paused for review",
                        wave=2,
                        phase="BLOCKED",
                        env_file=env_path,
                        dedup_file=dedup_path,
                        session_tag="s1",
                    )
                    self.assertTrue(r1["ok"])
                    self.assertNotIn("skipped", r1)
                    mock_ssl.assert_called_once()
                    fake_smtp.login.assert_called_once_with("123456@qq.com", "supersecret16chr")
                    sent_msg = fake_smtp.send_message.call_args[0][0]
                    self.assertEqual(sent_msg["From"], "123456@qq.com")
                    self.assertEqual(sent_msg["To"], "123456@qq.com")
                    self.assertIn("[CCF科研-需人工处理]", sent_msg["Subject"])

                    # Identical event must be deduplicated without calling SMTP again.
                    r2 = ne.send_alert(
                        category="needs_confirmation",
                        project_title="TestProj",
                        project_dir="/nas/proj",
                        reason="Paused for review",
                        wave=2,
                        phase="BLOCKED",
                        env_file=env_path,
                        dedup_file=dedup_path,
                        session_tag="s1",
                    )
                    self.assertTrue(r2["ok"])
                    self.assertEqual(r2.get("skipped"), "duplicate")
                    self.assertEqual(mock_ssl.call_count, 1)

                # Category filter works
                r_filt = ne.send_alert(
                    category="finished",
                    project_title="TestProj",
                    project_dir="/nas/proj",
                    reason="Done",
                    env_file=env_path,
                    events_override="needs_confirmation",
                )
                self.assertFalse(r_filt["ok"])
                self.assertEqual(r_filt.get("skipped"), "category_filtered")

                # Secret must never leak in error messages
                with patch(
                    "notify_email.smtplib.SMTP_SSL",
                    side_effect=RuntimeError("auth failed for supersecret16chr"),
                ), patch(
                    "notify_email.smtplib.SMTP",
                    side_effect=RuntimeError("587 failed for supersecret16chr"),
                ):
                    r_err = ne.send_alert(
                        category="finished",
                        project_title="TestProj",
                        project_dir="/nas/proj",
                        reason="Done",
                        env_file=env_path,
                        retry_delays=(0, 0),
                    )
                    self.assertFalse(r_err["ok"])
                    self.assertEqual(r_err["attempts"], 3)
                    self.assertNotIn("supersecret16chr", r_err["error"])
                    self.assertIn("***", r_err["error"])

    def test_notify_email_retry_and_587_fallback(self):
        cfg = {
            "configured": True,
            "disabled": False,
            "host": "smtp.qq.com",
            "port": 465,
            "user": "123456@qq.com",
            "password": "secret16password",
            "recipients": ["123456@qq.com"],
            "events": ["needs_confirmation"],
        }
        fake_smtp_587 = MagicMock()
        fake_ctx_587 = MagicMock()
        fake_ctx_587.__enter__.return_value = fake_smtp_587
        sleeps = []
        with patch("notify_email.smtplib.SMTP_SSL", side_effect=OSError("465 timeout")) as mock_ssl, patch(
            "notify_email.smtplib.SMTP", return_value=fake_ctx_587
        ) as mock_587, patch("notify_email.time.sleep", side_effect=lambda s: sleeps.append(s)):
            res = ne.send_smtp_email(cfg, "subj", "body")
        self.assertTrue(res["ok"])
        self.assertEqual(res["port"], 587)
        self.assertEqual(res["attempts"], 3)
        self.assertEqual(mock_ssl.call_count, 2)
        mock_587.assert_called_once_with("smtp.qq.com", 587, timeout=20)
        fake_smtp_587.starttls.assert_called_once()
        fake_smtp_587.login.assert_called_once_with("123456@qq.com", "secret16password")
        self.assertEqual(sleeps, [3, 10])

        # SMTPAuthenticationError must stop on attempt 1 without retry or leaking password
        with patch(
            "notify_email.smtplib.SMTP_SSL",
            side_effect=smtplib.SMTPAuthenticationError(535, b"bad auth secret16password"),
        ) as mock_auth_ssl, patch("notify_email.time.sleep") as mock_sleep:
            res_auth = ne.send_smtp_email(cfg, "subj", "body")
        self.assertFalse(res_auth["ok"])
        self.assertEqual(res_auth["attempts"], 1)
        self.assertEqual(mock_auth_ssl.call_count, 1)
        mock_sleep.assert_not_called()
        self.assertNotIn("secret16password", res_auth["error"])

    def test_email_log_tag_does_not_break_check_attention(self):
        import re

        sample_log = (
            "[2026-12-17 17:10:00][ccf-autoresearch-daemon] Started daemon | project=/nas/p\n"
            "[2026-12-17 17:15:00][ccf-autoresearch-daemon] Paused for user review of run_1: OOM\n"
            "[2026-12-17 17:15:01][ccf-autoresearch-email] Sent email alert (category=needs_confirmation)\n"
        )
        entries = re.findall(
            r"(?m)^\[([0-9 :\-]+)\]\[ccf-autoresearch-daemon\] (.*)$", sample_log
        )
        snap = dict(live=False, entries=entries, wave=1, phase="WAITING", active=[], expired=False)
        out = ca.classify(snap)
        self.assertEqual(out["status"], "needs_confirmation")


if __name__ == "__main__":
    unittest.main()

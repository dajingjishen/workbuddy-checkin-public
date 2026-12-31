#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
98堂（色花堂）每日自动签到 —— GitHub Actions 版

参考实现：Idealisten/sehuatang-autosign（sehuatang_sign.py）+ qd-today 98堂.har

流程：
  1. 通过站点 JS 安全网关（首页 var safeid → _safe cookie）
  2. 登录态复用（Cookie 持久化）；失效时用账号密码登录（支持可选 2FA gacode）
     登录需先过 SceneCaptcha（scene=login），ticket 以 captcha_ticket 字段随登录表单提交
  3. 签到页（plugin.php?id=dd_sign:index）判断今日是否已签到
  4. 未签到时求解 SceneCaptcha（scene=sign），ticket 随 plugin.php?id=dd_sign&ac=sign_v2 提交
  5. 验证码求解（GoCaptcha：click/slide/drag/rotate）：
     - click 直接刷新跳过
     - slide / drag：Canny 边缘 + matchTemplate（TM_CCOEFF_NORMED）取左上角坐标
       slide 的 y 固定为 display_y，drag 取匹配左上角 xy
     - rotate：逐角度旋转 thumbnail 与主图中心裁剪做匹配，取最优角度

环境变量：
  SEHUATANG_USER          用户名（必填）
  SEHUATANG_PASS          密码（必填）
  SEHUATANG_TOTP_SECRET   2FA 安全密钥（可选）
  SEHUATANG_BASE          站点地址（默认 https://sehuatang.org）
  SEHUATANG_STATE_FILE    Cookie 状态文件路径（默认 sehuatang_state.json）

输出：
  stdout 打印 Markdown 摘要；--result 指定 result.json 路径
"""

import base64
import hashlib
import hmac
import json
import os
import re
import struct
import sys
import time

import numpy as np
import requests

try:
    import cv2
except ImportError:
    cv2 = None

BASE = os.environ.get("SEHUATANG_BASE", "https://sehuatang.org").rstrip("/")
USER = os.environ.get("SEHUATANG_USER", "").strip()
PASS = os.environ.get("SEHUATANG_PASS", "")
TOTP_SECRET = os.environ.get("SEHUATANG_TOTP_SECRET", "").strip()
QUESTION_ID = os.environ.get("SEHUATANG_QUESTION_ID", "").strip()
QUESTION_ANSWER = os.environ.get("SEHUATANG_ANSWER", "")
STATE_FILE = os.environ.get("SEHUATANG_STATE_FILE", "sehuatang_state.json")

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")

TIMEOUT = 30
CAPTCHA_MAX_RETRIES = 10


def totp_code(secret: str) -> str:
    """标准 TOTP (RFC 6238, SHA1, 30s, 6 位)。兼容 base32（可带空格/-）。"""
    s = re.sub(r"[=\s\-]", "", secret.upper())
    pad = "=" * ((-len(s)) % 8)
    key = base64.b32decode(s + pad)
    counter = struct.pack(">Q", int(time.time()) // 30)
    h = hmac.new(key, counter, hashlib.sha1).digest()
    o = h[-1] & 0x0F
    return "%06d" % (struct.unpack(">I", h[o:o + 4])[0] & 0x7FFFFFFF) % 1000000


def _decode(b64: str):
    raw = base64.b64decode(b64.split(",", 1)[-1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)


def _edges(img, alpha=None):
    bgr = img[:, :, :3] if img.ndim == 3 and img.shape[2] == 4 else img
    e = cv2.Canny(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 100, 200)
    if alpha is not None:
        e[alpha == 0] = 0
    return e


def solve_slide(data):
    master = _decode(data["master_image_base64"])
    thumb = _decode(data["thumb_image_base64"])
    alpha = thumb[:, :, 3] if thumb.ndim == 3 and thumb.shape[2] == 4 else None
    res = cv2.matchTemplate(_edges(master), _edges(thumb, alpha), cv2.TM_CCOEFF_NORMED)
    _, _, _, loc = cv2.minMaxLoc(res)
    return "%d,%d" % (loc[0], int(data.get("display_y", 0)))


def solve_drag(data):
    master = _decode(data["master_image_base64"])
    thumb = _decode(data["thumb_image_base64"])
    alpha = thumb[:, :, 3] if thumb.ndim == 3 and thumb.shape[2] == 4 else None
    res = cv2.matchTemplate(_edges(master), _edges(thumb, alpha), cv2.TM_CCOEFF_NORMED)
    _, _, _, loc = cv2.minMaxLoc(res)
    return "%d,%d" % (loc[0], loc[1])


def solve_rotate(data):
    master = _decode(data["master_image_base64"])
    thumb = _decode(data["thumb_image_base64"])
    H, W = master.shape[:2]
    h, w = thumb.shape[:2]
    cy, cx = H // 2, W // 2
    crop = master[cy - h // 2: cy + h // 2, cx - w // 2: cx + w // 2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (w // 2, h // 2), int(w // 2 * 0.9), 255, -1)
    best_angle, best_score = 0, -1e9
    for angle in range(0, 360):
        M = cv2.getRotationMatrix2D((w // 2, h // 2), -angle, 1.0)
        rot = cv2.warpAffine(thumb, M, (w, h))
        res = cv2.matchTemplate(crop, rot, cv2.TM_CCORR_NORMED, mask=mask)
        score = float(res[0][0])
        if score > best_score:
            best_score, best_angle = score, angle
    return str(best_angle)


class ShtClient:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": UA,
                               "Accept-Language": "zh-CN,zh;q=0.9"})

    # ---------- 基础 ----------
    def load_state(self):
        if not os.path.isfile(STATE_FILE):
            return False
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                cookies = json.load(f)
            for k, v in (cookies or {}).items():
                self.s.cookies.set(k, str(v))
            return True
        except Exception:
            return False

    def save_state(self):
        try:
            with open(STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(self.s.cookies.get_dict(), f, ensure_ascii=False, indent=2)
        except Exception as e:
            sys.stderr.write("state save failed: %s\n" % e)

    def pass_gate(self):
        r = self.s.get(BASE + "/", timeout=TIMEOUT)
        for _ in range(2):
            if "var safeid=" not in r.text:
                return
            m = re.search(r"var safeid='([^']+)'", r.text)
            if not m:
                raise RuntimeError("safeid parse failed")
            self.s.cookies.set("_safe", m.group(1))
            r = self.s.get(BASE + "/", timeout=TIMEOUT)
        raise RuntimeError("safe gate not passed")

    def discuz_uid(self):
        r = self.s.get(BASE + "/", timeout=TIMEOUT)
        m = re.search(r"discuz_uid\s*=\s*'(\d+)'", r.text)
        return m.group(1) if m else ""

    def logged_in(self):
        return self.discuz_uid() not in ("", "0")

    # ---------- 验证码 ----------
    def captcha_get(self, scene):
        r = self.s.post("%s/misc.php?mod=captcha&scene=%s&action=get" % (BASE, scene),
                        headers={"X-Requested-With": "XMLHttpRequest",
                                 "Referer": BASE + "/"},
                        timeout=TIMEOUT)
        return r.json()

    def solve_and_ticket(self, scene, max_retries=CAPTCHA_MAX_RETRIES):
        if cv2 is None:
            raise RuntimeError("缺少 opencv（pip install opencv-python-headless）")
        for attempt in range(1, max_retries + 1):
            time.sleep(2.0)  # 避免 429 频率限制
            res = self.captcha_get(scene)
            if res.get("code") != 200:
                if "未启用" in str(res.get("message", "")):
                    return ""  # 服务端未启用验证码
                continue
            data = res.get("data") or {}
            ctype = data.get("type")
            if ctype == "click":
                continue  # 点选复杂，直接刷新
            try:
                if ctype == "slide":
                    value = solve_slide(data)
                elif ctype == "drag":
                    value = solve_drag(data)
                elif ctype == "rotate":
                    value = solve_rotate(data)
                else:
                    continue
            except Exception:
                continue
            chk = self.s.post("%s/misc.php?mod=captcha&scene=%s&action=check" % (BASE, scene),
                              headers={"X-Requested-With": "XMLHttpRequest",
                                       "Referer": BASE + "/"},
                              data={"captcha_id": data.get("captcha_id", ""),
                                    "value": str(value)},
                              timeout=TIMEOUT)
            c = chk.json()
            if c.get("data") == "ok" and c.get("ticket"):
                return c["ticket"]
        raise RuntimeError("验证码 %d 次尝试未通过（scene=%s）" % (max_retries, scene))

    # ---------- 登录 ----------
    def login(self):
        r = self.s.get(BASE + "/member.php?mod=logging&action=login&infloat=yes"
                       "&handlekey=login&inajax=1&ajaxtarget=fwin_content_login",
                       timeout=TIMEOUT)
        mh = re.search(r"loginhash=([A-Za-z0-9]+)", r.text)
        fh = re.search(r'name="formhash"\s+value="([a-f0-9]+)"', r.text)
        if not mh or not fh:
            raise RuntimeError("login form parse failed")
        data = {"formhash": fh.group(1), "loginfield": "username",
                "username": USER, "password": PASS,
                "questionid": QUESTION_ID or "0",
                "answer": QUESTION_ANSWER,
                "cookietime": "2592000", "referer": "",
                "loginsubmit": "yes"}
        if TOTP_SECRET:
            data["gacode"] = totp_code(TOTP_SECRET)
        ticket = self.solve_and_ticket("login")
        if ticket:
            data["captcha_ticket"] = ticket
        r = self.s.post(BASE + "/member.php?mod=logging&action=login&loginsubmit=yes"
                        "&handlekey=login&loginhash=%s&inajax=1" % mh.group(1),
                        data=data, timeout=TIMEOUT)
        if "登录成功" not in r.text and not self.logged_in():
            if TOTP_SECRET:
                data["gacode"] = totp_code(TOTP_SECRET)
                r = self.s.post(BASE + "/member.php?mod=logging&action=login&loginsubmit=yes"
                                "&handlekey=login&loginhash=%s&inajax=1" % mh.group(1),
                                data=data, timeout=TIMEOUT)
            if "登录成功" not in r.text and not self.logged_in():
                snippet = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r.text))[:200]
                raise RuntimeError("login failed: %s" % snippet)

    # ---------- 签到 ----------
    def signed_status(self):
        r = self.s.get(BASE + "/plugin.php?id=dd_sign:index", timeout=TIMEOUT)
        if "插件不存在或已关闭" in r.text:
            return "plugin_off"
        if "维护" in r.text:
            return "maintenance"
        if re.search(r'id="signin-btn"', r.text):
            return "not_signed"
        if "已签到" in r.text:
            return "signed"
        return "not_signed"

    def do_sign(self):
        ticket = self.solve_and_ticket("sign")
        r = self.s.post(BASE + "/plugin.php?id=dd_sign&ac=sign_v2",
                        headers={"X-Requested-With": "XMLHttpRequest",
                                 "Referer": BASE + "/plugin.php?id=dd_sign:index"},
                        data={"captcha_ticket": ticket} if ticket else {},
                        timeout=TIMEOUT)
        try:
            j = r.json()
        except Exception:
            raise RuntimeError("sign non-json: %s" % re.sub(r"\s+", " ", r.text)[:160])
        if j.get("code") == 200:
            return "ok", str(j.get("message", "签到成功"))
        return "error", str(j.get("message", "unknown"))

    def run(self):
        self.pass_gate()
        if not self.load_state() or not self.logged_in():
            self.login()
        self.save_state()
        status = self.signed_status()
        if status == "signed":
            return {"status": "ok", "action": "skip_already_signed", "msg": "今日已签到"}
        if status == "plugin_off":
            raise RuntimeError("签到插件未开启")
        if status == "maintenance":
            raise RuntimeError("网站维护中")
        st, msg = self.do_sign()
        self.save_state()
        if st == "ok":
            return {"status": "ok", "action": "clicked", "msg": msg}
        raise RuntimeError("签到返回：%s" % msg)


def main():
    result_path = "./sehuatang_result.json"
    args = sys.argv[1:]
    if "--result" in args:
        result_path = args[args.index("--result") + 1]

    result = {"status": "error", "action": "failed", "msg": "", "detail": {}}
    try:
        if not USER or not PASS:
            raise RuntimeError("缺少 SEHUATANG_USER / SEHUATANG_PASS")
        result = ShtClient().run()
    except Exception as e:
        result["msg"] = str(e)

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    LABEL = {"clicked": "✅ 签到成功",
             "skip_already_signed": "⏭️ 今日已签到",
             "failed": "❌ 签到失败"}
    print("## 98堂（色花堂）签到结果\n")
    print("| 项目 | 值 |")
    print("|---|---|")
    print("| 站点 | %s |" % BASE)
    print("| 结果 | %s |" % LABEL.get(result.get("action"), result.get("action")))
    msg = re.sub(r"\s+", " ", result.get("msg", ""))[:160]
    print("| 信息 | %s |" % (msg or "-"))
    if result.get("status") == "error":
        print("\n> ⚠️ 签到失败，请检查凭据或站点变化。")
    sys.exit(0 if result.get("status") == "ok" else 1)


if __name__ == "__main__":
    main()
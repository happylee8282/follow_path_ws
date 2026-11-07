/*
 * live.js — 실장비 값으로 화면을 그리고, 버튼을 실제 조작으로 잇는다.
 *
 * serve.py 의 GET /api/live (장비 서버 engine.py + 이 PC 상태)를 1초마다 읽어
 *   - 작업자 화면 (#/Main): 카메라 · 로봇팔 · PC · 노즐·압력 카드, 작업 단계 4칸, 본딩 순서, 오늘 기록·리포트
 *   - 장비 상태 (#/Status): 카메라 · 로봇팔 · PC 카드와 맨 위 요약
 * 을 실데이터로 바꾼다. 개발자 모드 (#/Debug) 는 머리 줄 · 토출 테스트 · 본딩 토출 · 로그 · 고급 정합 설정만 실장비, 나머지는 시연 데이터.
 *
 * 화면 파일(dc/*.dc.html)은 고치지 않는다. dc-runtime.js 가 컴포넌트를 만들 때 DCLive.install(name, Comp) 를 부르면
 * 여기서 그 컴포넌트의 tick · renderVals · 버튼 처리기를 감싼다 (캔버스에서 다시 내보낸 파일도 그대로 쓸 수 있게).
 * 바꾸는 값의 이름(state 필드, renderVals 가 돌려주는 키)은 지금 dc 파일의 것이라, 화면 구조가 크게 바뀌면 여기도 맞춰야 한다.
 *
 * 조작은 모두 serve.py POST /api/ctl/* 로 (작업 시작·정지·이어 하기·취소, 작업 설정·노즐·압력, FR5 복구·홈, 카메라 대기 모드,
 * 드라이버 다시 시작, 토출 테스트, 본딩 토출). 장비에 닿는 것은 serve.py(ctl.py · engine.py)가 다시 검사한다.
 * 시연 데이터로 보기: 주소에 ?demo=1 (또는 scenario · failDemo · pcDemo 같은 시연 스위치)를 붙이거나, index.html 을 파일로 열 때.
 */
(function () {
  'use strict';

  var POLL_MS = 1000;
  var STALE_S = 6;
  var L = null;            // 마지막 /api/live
  var at = 0;              // 그것을 받은 이 브라우저 시각 (ms)
  var fetchErr = '';       // serve.py 에 못 닿았을 때
  var available = null;    // false = serve.py --no-live (404)
  var PART_NO = { frame: 1, speakerL: 2, speakerR: 3, templeL: 4, templeR: 5 };

  // ---------------------------------------------------------------- 모드 · 받아오기
  function hashQuery() {
    var h = location.hash || '';
    try { h = decodeURIComponent(h); } catch (e) { /* 그대로 */ }
    var i = h.indexOf('?');
    return new URLSearchParams(i >= 0 ? h.slice(i + 1) : '');
  }
  function page() {
    var h = (location.hash || '').replace(/^#\/?/, '');
    return (h.split('?')[0] || 'Main').toLowerCase();
  }
  function demoMode() {
    if (location.protocol === 'file:' || available === false) return true;
    var q = hashQuery();
    return q.get('demo') === '1' || q.has('scenario') || q.has('failDemo') || q.has('pcDemo') || q.has('verifyFail');
  }
  function isLive() { return !demoMode(); }

  // 조작 요청 (serve.py POST /api/ctl/*) — 실패하면 서버가 보낸 이유로 reject
  function post(name, body) {
    return fetch('api/ctl/' + name, {
      method: 'POST', cache: 'no-store',
      headers: { 'Content-Type': 'application/json', 'X-Bonding-Dashboard': '1' },
      body: JSON.stringify(body || {}),
    }).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (d) {
        if (!r.ok) throw new Error(d.error || ('응답 ' + r.status));
        return d;
      });
    });
  }
  function age() { return L ? (Date.now() - at) / 1000 : Infinity; }
  function fresh() { return !!(L && L.ok && !fetchErr && age() < STALE_S); }
  // 서버 시각(초) → 이 브라우저 시각(ms) (다른 PC 에서 봐도 시계 차이를 없앤다)
  function toClient(ts) { return L && ts ? ts * 1000 + (at - L.t * 1000) : 0; }

  function poll() {
    if (demoMode()) { badge(); extraRender(); return setTimeout(poll, POLL_MS); }
    fetch('api/live', { cache: 'no-store' }).then(function (r) {
      if (r.status === 404) { available = false; return null; }
      if (!r.ok) throw new Error('serve.py 응답 ' + r.status);
      return r.json();
    }).then(function (d) {
      if (d) { L = d; at = Date.now(); fetchErr = ''; available = true; }
    }).catch(function (e) {
      fetchErr = String(e && e.message || e);
    }).then(function () {
      badge();
      evPull();
      extraRender();
      setTimeout(poll, POLL_MS);
    });
  }

  // ---------------------------------------------------------------- 장비 이벤트 기록 (serve.py GET /api/events · events.py)
  // 개발자 모드 «로그»와 탭 아래 «… 로그» 칸은 이것으로 채운다 (시연 로그 대신, 2026-11-05 사용자 «로봇팔 동작 상태와 시스템 오류 로그도»):
  // 로봇팔 상태 변화 · 드라이버 ERROR/WARN 줄 · 서버 기록 줄(엔진 · 조작) · PC 이상. 개발자 모드를 볼 때만 가져온다 (/api/live 의 ev.seq 가 바뀌면).
  var EVS = { seq: 0, list: [], busy: false, clrAll: 0, clrMod: {}, err: '', got: false };
  function evPull() {
    var H = L && L.ev;
    if (!H || EVS.busy || page() !== 'debug') return;
    if (H.seq < EVS.seq) { EVS.seq = 0; EVS.list = []; }
    if (EVS.got && H.seq === EVS.seq) return;
    EVS.busy = true;
    fetch('api/events?after=' + EVS.seq, { cache: 'no-store' }).then(function (r) {
      if (!r.ok) throw new Error('응답 ' + r.status);
      return r.json();
    }).then(function (d) {
      (d.events || []).forEach(function (e) { if (e.seq > EVS.seq) EVS.list.push(e); });
      if (EVS.list.length > 4000) EVS.list = EVS.list.slice(-4000);
      EVS.seq = Math.max(EVS.seq, d.seq || 0);
      EVS.err = '';
      EVS.got = true;
    }).catch(function (e) { EVS.err = String(e && e.message || e); }).then(function () { EVS.busy = false; });
  }
  // Debug 의 logs 를 이벤트로 (이 화면의 인증 · 권한 줄은 그대로 두고 합침). 바뀐 때만 다시 만든다.
  function syncLogs(comp) {
    var key = EVS.seq + ':' + EVS.list.length + ':' + EVS.clrAll + ':' + JSON.stringify(EVS.clrMod);
    if (comp.__evKey === key) return;
    comp.__evKey = key;
    var off = L ? at - L.t * 1000 : 0;               // 서버 시각 → 이 브라우저 시각 (toClient 와 같음, 한 번만 계산)
    var real = [];
    EVS.list.forEach(function (e) {
      if (e.seq <= EVS.clrAll || e.seq <= (EVS.clrMod[e.mod] || 0)) return;
      real.push({ id: 100000000 + e.seq, ts: e.ts * 1000 + off, lv: e.lv, mod: e.mod, msg: e.msg, kv: e.kv || '', key: '', live: 1 });
    });
    var ui = (comp.state.logs || []).filter(function (l) { return !l.live; });
    var all = ui.concat(real).sort(function (a, b) { return a.ts - b.ts; });
    if (all.length > 4000) all = all.slice(-4000);
    comp.setState({ logs: all });
  }

  // ---------------------------------------------------------------- 화면 구석의 표시 (실데이터 / 시연 / 연결 끊김)
  var badgeEl = null;
  function badge() {
    if (!document.body) return;
    if (!badgeEl) {
      badgeEl = document.createElement('div');
      badgeEl.id = 'live-badge';                           // (다듬기 CSS 의 점 깜빡임)
      badgeEl.setAttribute('role', 'status');
      badgeEl.style.cssText = 'position:fixed;left:16px;bottom:16px;z-index:2147483000;display:flex;align-items:center;gap:8px;max-width:calc(100vw - 32px);' +
        'padding:8px 14px;border-radius:999px;background:#FFFFFF;border:1px solid #D5DBE3;box-shadow:0 6px 18px -8px rgba(16,24,40,.35);' +
        "font:500 13px/1.3 'IBM Plex Sans KR','Noto Sans CJK KR','Noto Sans KR',system-ui,sans-serif;color:#121722;pointer-events:none";
      document.body.appendChild(badgeEl);
      document.body.style.paddingBottom = '64px';      // 맨 아래 버튼이 표시에 가리지 않게
    }
    var dot = '#C9D1DB';
    var text;
    var pg = page();
    var pad = function (n) { return String(n).padStart(2, '0'); };
    var hms = function (ms) { var d = new Date(ms); return pad(d.getHours()) + ':' + pad(d.getMinutes()) + ':' + pad(d.getSeconds()); };
    if (demoMode()) {
      dot = '#C77700';
      text = available === false ? '시연 데이터 · serve.py 가 실데이터 없이 떠 있어요 (--no-live)' : location.protocol === 'file:' ? '시연 데이터 · 파일로 열었어요 (serve.py 로 띄우면 실데이터)' : '시연 데이터 · 주소에서 demo · scenario 를 빼면 실데이터';
    } else if (pg === 'debug') {
      dot = '#C77700';
      text = '개발자 모드: 머리 줄 · 로그 · «카메라» 현재 상태 촬영 · «본딩» 토출 테스트 · 본딩 토출 · «로봇팔» · 아래 덧붙인 칸만 실장비예요 · 나머지는 시연 데이터';
    } else if (fetchErr) {
      dot = '#D92D20';
      text = '대시보드 서버(serve.py)에 연결할 수 없어요' + (L ? ' · 마지막 값 ' + hms(at) : '');
    } else if (!L || L.waiting) {
      text = '실데이터 불러오는 중…';
    } else if (!fresh()) {
      dot = '#D92D20';
      var e = (L.src && L.src.auto && L.src.auto.err) || (L.src && L.src.fr5 && L.src.fr5.err) || '';
      text = '장비 서버 응답 없음' + (e ? ' · ' + e.slice(0, 80) : '') + ' · 마지막 값 ' + hms(at);
    } else {
      dot = '#12A36D';
      text = '실데이터 · ' + hms(toClient(L.t));
    }
    badgeEl.innerHTML = '<span style="width:9px;height:9px;flex:none;border-radius:50%;background:' + dot + '"></span><span></span>';
    badgeEl.lastChild.textContent = text;
  }

  // ---------------------------------------------------------------- 공용 모양 (dc 파일의 색과 같게)
  var TONE = {
    ok: { fg: '#121722', dot: '#12A36D' },
    warn: { fg: '#8A4B00', dot: '#C77700' },
    bad: { fg: '#B42318', dot: '#D92D20' },
    run: { fg: '#1748A8', dot: '#1F5FD6' },
    info: { fg: '#121722', dot: '#C9D1DB' },
  };
  function row(k, v, tone) { return { k: k, v: v, fg: TONE[tone].fg, dot: TONE[tone].dot }; }
  function chip(tone, text) {
    if (tone === 'bad') return { chip: text, chipBg: '#FDECEA', chipFg: '#B42318', border: '1.5px solid #E3A8A3' };
    if (tone === 'warn') return { chip: text, chipBg: '#FFF1DB', chipFg: '#8A4B00', border: '1.5px dashed #E0B66C' };
    if (tone === 'run') return { chip: text, chipBg: '#EAF1FE', chipFg: '#1748A8', border: '1.5px solid #9DBCF2' };
    return { chip: text, chipBg: '#E5F4EC', chipFg: '#0A6A4A', border: '1px solid #E2E7EE' };
  }
  var BTN_OFF = { disabled: true, bg: '#EEF1F5', fg: '#6B7585', border: '1px solid #E2E7EE', cursor: 'not-allowed' };
  var BTN_SEC = { disabled: false, bg: '#FFFFFF', fg: '#121722', border: '1.5px solid #C9D1DB', cursor: 'pointer' };
  var ICON = {
    check: 'M5 12.5l4.2 4.2L19 7',
    alert: 'M12 4L2.8 19.5h18.4zM12 10v4.5M12 17.2v.3',
    thermo: 'M10 14.5V5a2 2 0 1 1 4 0v9.5a4 4 0 1 1-4 0zM12 9v7',
    refresh: 'M20 11a8 8 0 1 0-2.3 5.7M20 5v6h-6',
    clock: 'M12 3.5a8.5 8.5 0 1 0 0 17a8.5 8.5 0 1 0 0-17zM12 7.5V12l3 2',
    hand: 'M8 13V6.5a1.5 1.5 0 0 1 3 0V12M11 11V5a1.5 1.5 0 0 1 3 0v6M14 11V6.5a1.5 1.5 0 0 1 3 0V14a6 6 0 0 1-6 6h-.6a5 5 0 0 1-3.9-1.9L4.3 15a1.5 1.5 0 0 1 2.3-1.9L8 14.5',
  };
  var pad2 = function (n) { return String(n).padStart(2, '0'); };
  function hms(ms) { var d = new Date(ms); return pad2(d.getHours()) + ':' + pad2(d.getMinutes()) + ':' + pad2(d.getSeconds()); }
  function ago(ms) {
    var s = Math.max(0, (Date.now() - ms) / 1000);
    if (s < 60) return Math.round(s) + '초 전';
    if (s < 3600) return Math.floor(s / 60) + '분 전';
    return Math.floor(s / 3600) + '시간 ' + Math.floor((s % 3600) / 60) + '분 전';
  }
  function dur(s) {
    if (s == null) return '—';
    if (s >= 86400) return Math.floor(s / 86400) + '일 ' + Math.floor((s % 86400) / 3600) + '시간';
    if (s >= 3600) return Math.floor(s / 3600) + '시간 ' + Math.floor((s % 3600) / 60) + '분';
    return Math.max(1, Math.round(s / 60)) + '분';
  }
  function f1(v) { return v == null ? '—' : Number(v).toFixed(1); }
  // dc 파일의 fmtS 와 같은 모양 (12초 · 2분 34초)
  function fmtS(v) {
    var x = Math.max(0, v || 0);
    if (x >= 60) { var m = Math.floor(x / 60); var r = Math.floor(x - m * 60); return m + '분' + (r ? ' ' + r + '초' : ''); }
    if (x < 10) { var q = Math.round(x * 10) / 10; return (q % 1 === 0 ? q.toFixed(0) : q.toFixed(1)) + '초'; }
    return Math.floor(x) + '초';
  }
  // 부품 이름 — 지그 STEP(BONDING_FIXING_JIG_1028_1.step) 어셈블리 이름을 줄인 것 (2026-11-05 사용자 요청 — 시연·실데이터 모두).
  // STEP 원래 이름: AG_COVER_REAR · AG_SPEAKER_MODULE_LEFT_ASM(path2, AG_BRACKET_SPK_UPPER_L 포함) · AG_SPEAKER_MODULE_RIGHT_ASM ·
  // AG_TEMPLE_LOWER_LEFT · AG_TEMPLE_LOWER_RIGHT — 길어서 본딩 순서 블록이 줄마다 높이가 달라졌다 → 짧은 이름으로
  var STP = { frame: 'Cover_Rear', speakerL: 'Speaker_Left', speakerR: 'Speaker_Right', templeL: 'Temple_Left', templeR: 'Temple_Right' };
  var KO_STP = [['L 안경다리', STP.templeL], ['R 안경다리', STP.templeR], ['L 스피커', STP.speakerL], ['R 스피커', STP.speakerR], ['안경테', STP.frame]];
  function partName(id) { return STP[id] || id; }
  function stpText(s) {
    if (s.indexOf('안경') < 0 && s.indexOf('스피커') < 0) return s;
    KO_STP.forEach(function (p) { s = s.split(p[0]).join(p[1]); });
    return s;
  }
  // 작업 화면 그림(StageView)은 이름을 파일 안의 CAD 데이터에서 가져와서, 그려 줄 값의 글자를 바꾼다
  function stpDeep(v, depth) {
    if (typeof v === 'string') return stpText(v);
    if (!v || typeof v !== 'object' || depth > 6) return v;
    if (Array.isArray(v)) { for (var i = 0; i < v.length; i++) v[i] = stpDeep(v[i], depth + 1); return v; }
    Object.keys(v).forEach(function (k) { if (typeof v[k] !== 'function') v[k] = stpDeep(v[k], depth + 1); });
    return v;
  }
  // 좁은 칸(지그 전체 그림 이름표)에서는 밑줄(_) 자리에서 줄을 바꾼다
  var ZW = '​';
  function wrapUnderscore(s) { return String(s == null ? '' : s).replace(/_(?!​)/g, '_' + ZW); }
  var BLK = '#app [data-slot] > button';                          // 본딩 순서 블록 (dc: [잡는 점][순서 번호][#번호 이름] / 상태·시간 / 막대)
  // 본딩 순서 블록의 부품 그림 (번호 옆, 작게) = 지그 그림(StageView)과 같은 CAD 외곽선을 줄인 것 — 지그 1028 STEP 의 위에서 본 모습.
  // 모두 지그에 놓인 방향 그대로 (안경다리도 세워서 — 눕히면 Left·Right 가 구분이 안 됐다, 2026-11-05 사용자). 지그 그림처럼 Left 는 왼쪽,
  // 끝이 바깥으로 휜다. StageView 를 불러올 때 그 jig() 데이터로 한 번 만든다 (installStage).
  function partIcons(Comp) {
    var J;
    try { J = Comp.prototype.jig.call({}); } catch (e) { return; }
    if (!J || !J.parts || document.getElementById('live-part-icons')) return;
    var rules = (J.order || []).map(function (id) {
      var P = J.parts[id], b = P && P.bbox, m = 2;
      if (!b || !P.coarse || !STP[id]) return '';
      var vb = [b[0] - m, b[1] - m, b[2] - b[0] + 2 * m, b[3] - b[1] + 2 * m];
      var svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="' + vb.map(function (n) { return n.toFixed(2); }).join(' ') + '">' +
        '<path d="' + P.coarse + '" fill="#FFFFFF" fill-rule="evenodd" stroke="#475467" stroke-width="1.3" stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>';
      return BLK + '[aria-label^="' + STP[id] + ',"] > span:first-child::after { content: ""; background-image: url("data:image/svg+xml,' + encodeURIComponent(svg) + '"); }\n';
    });
    var css = document.createElement('style');
    css.id = 'live-part-icons';
    css.textContent = rules.join('');
    (document.head || document.documentElement).appendChild(css);
  }
  (function stpStyle() {
    var blk = BLK;
    var row1 = blk + ' > span:first-child';
    var css = document.createElement('style');
    css.id = 'live-stp-style';
    css.textContent =
      '#app [data-slot] { min-width: 0; }\n' +
      // 다섯 칸이 줄 폭을 똑같이 나눠 쓰고(좁으면 가로로 밀기), 블록 높이도 같게
      // (빈 칸은 안쪽 여백·테두리가 있어 기준 폭 0 이면 그만큼(26px) 블록보다 넓어졌다 → border-box + 같은 기준 폭 200px 에서 똑같이 늘림)
      '#app [data-sched] > div { flex: 1 1 200px !important; min-width: 200px; box-sizing: border-box; }\n' +
      blk + ' { height: 100%; }\n' +
      // 상태 줄(«진행 중 · 정합   1분 19초 / 4분 24초»)은 늘 한 줄 — 시간이 1초마다 길어졌다 짧아지면 두 줄로 접혔다 펴지며 블록이 커졌다 작아졌다
      // (2026-11-05 사용자). ✕ 아래 자리까지 쓰고, 그래도 모자라면 상태 글자만 «…»로 줄인다. 진행 막대도 같은 폭
      blk + ' > span:nth-child(2) { margin-right: -32px; flex-wrap: nowrap; }\n' +
      blk + ' > span:nth-child(2) > span:first-child { min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }\n' +
      blk + ' > span:nth-child(2) > span:last-child { flex: none; }\n' +
      blk + ' > span:nth-child(3) { margin-right: -32px; }\n' +
      // 첫 줄 = [잡는 점][순서 번호][부품 그림], 이름은 다음 줄 한 줄로 (오른쪽 위 ✕ 아래까지 써서 잘리지 않게)
      row1 + ' { flex-wrap: wrap; row-gap: 8px; }\n' +
      row1 + ' > span:last-child { order: 2; flex: 1 0 100%; margin-right: -32px; white-space: nowrap !important; overflow: hidden; text-overflow: ellipsis; font-size: 15px !important; line-height: 1.3; }\n' +
      // 부품 그림 칸 (그림 자체 · content 는 partIcons 가 부품마다 붙인다)
      // 세운 안경다리가 보이게 높이를 36px (가로로 긴 안경테는 폭에 맞춰 작게)
      row1 + '::after { order: 1; flex: none; width: 48px; height: 36px; border-radius: 8px; background: #EEF1F5 no-repeat center / 42px 32px; }\n' +
      '#app span[style*="translate(-50%, -50%)"][style*="0.88)"] { white-space: normal !important; flex-wrap: wrap; justify-content: center; width: max-content; max-width: 112px; ' +
      'text-align: center; font-size: 11px !important; line-height: 13px !important; column-gap: 3px; row-gap: 0; }\n';
    (document.head || document.documentElement).appendChild(css);
  })();
  // ---- 작업 완료 알림 소리 (2026-11-06 사용자 «작업이 끝나면 세련된 알림 소리»): 파일 없이 브라우저에서 만든 맑은 차임 —
  //   E 장조로 올라가는 네 음(E5 · G#5 · B5 · E6), 종소리처럼 배음 하나 + 옅은 메아리, 약 1.6초. 브라우저 자동 재생 규칙 때문에
  //   화면을 한 번 누르거나 키를 누른 뒤부터 소리가 난다 (작업 시작을 누르면 이미 풀려 있다).
  var AUDIO = { ctx: null };
  function audioCtx() {
    try {
      if (!AUDIO.ctx) { var AC = window.AudioContext || window.webkitAudioContext; if (!AC) return null; AUDIO.ctx = new AC(); }
      if (AUDIO.ctx.state === 'suspended') AUDIO.ctx.resume();
      return AUDIO.ctx;
    } catch (e) { return null; }
  }
  ['pointerdown', 'keydown'].forEach(function (ev) { window.addEventListener(ev, function () { audioCtx(); }, { capture: true, passive: true }); });
  function chimeDone() {
    var ctx = audioCtx();
    if (!ctx || ctx.state !== 'running') return;
    var t0 = ctx.currentTime + 0.03;
    var out = ctx.createGain();
    out.gain.value = 0.28;
    out.connect(ctx.destination);
    var dl = ctx.createDelay(1), fb = ctx.createGain(), wet = ctx.createGain();      // 옅은 메아리
    dl.delayTime.value = 0.19; fb.gain.value = 0.3; wet.gain.value = 0.3;
    dl.connect(fb); fb.connect(dl); dl.connect(wet); wet.connect(out);
    [[659.25, 0], [830.61, 0.12], [987.77, 0.24], [1318.51, 0.4]].forEach(function (n, i) {
      var t = t0 + n[1], last = i === 3;
      [[n[0], last ? 0.55 : 0.42, last ? 1.5 : 1.0], [n[0] * 2.01, 0.07, 0.45]].forEach(function (h) {   // 기음 + 종소리 배음
        var o = ctx.createOscillator(), g = ctx.createGain();
        o.type = 'sine';
        o.frequency.value = h[0];
        g.gain.setValueAtTime(0.0001, t);
        g.gain.exponentialRampToValueAtTime(h[1], t + 0.012);
        g.gain.exponentialRampToValueAtTime(0.0001, t + h[2]);
        o.connect(g); g.connect(out); g.connect(dl);
        o.start(t); o.stop(t + h[2] + 0.05);
      });
    });
  }
  window.DCChime = chimeDone;                               // (시험용: 콘솔에서 DCChime())

  // ---- 화면 다듬기 (2026-11-05 사용자 «홈페이지 이쁘게 · 애니메이션도») — CSS 만, 크기·자리는 바꾸지 않는다 (블록이 들썩이던 일 다시 없게).
  //   부드러운 버튼·카드 반응 · 카드 그림자 · 위쪽 은은한 배경 · 화면 열 때 칸이 차례로 떠오름 · 대화상자/알림 뜰 때 · 진행 막대 매끄럽게 ·
  //   작업 중이면 머리 칸 그림·진행 중 블록이 은은하게 숨 쉬고 막대에 빛이 지나감 · 작업 완료 체크가 톡.
  //   body.live-running / body.live-done 은 작업자 화면 renderVals 가 붙인다. 움직임 줄이기 설정(prefers-reduced-motion)이면 움직임 없음.
  (function polishStyle() {
    var hd = '#app section[aria-label="작업 진행"] > div:first-child > div:first-child > div:first-child';   // 머리 칸 그림 상자 (60×60)
    var runBlk = '#app [data-slot] > button[style*="background: rgb(243, 247, 255)"]';                        // 진행 중 본딩 순서 블록
    var cards = '#app div[style*="minmax(min(300px, 100%)"] > *';                                              // 위 네 카드
    var css = document.createElement('style');
    css.id = 'live-polish-style';
    css.textContent = [
      '#app { -webkit-font-smoothing: antialiased; }',
      '#app > div { background-image: radial-gradient(1200px 420px at 50% -160px, rgba(31, 95, 214, 0.07), transparent 70%) !important; background-repeat: no-repeat !important; }',
      '#app header { box-shadow: 0 1px 0 rgba(16, 24, 40, 0.02), 0 6px 16px -14px rgba(16, 24, 40, 0.25); }',
      '#app main > section, ' + cards + ' { box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04), 0 12px 28px -22px rgba(16, 24, 40, 0.28); }',
      '#app button, #app a, #app input { transition: background-color .18s ease, border-color .18s ease, color .18s ease, box-shadow .22s ease, transform .16s ease, filter .18s ease; }',
      '#app button:not(:disabled):hover { filter: brightness(0.97); }',
      '#app button:not(:disabled):active:not([data-slot] > button) { transform: translateY(1px) scale(0.985); }',
      '#app button:focus-visible, #app a:focus-visible, #app input:focus-visible { outline: 3px solid rgba(31, 95, 214, 0.35); outline-offset: 2px; }',
      cards + ':is(a, button):hover { transform: translateY(-2px); box-shadow: 0 2px 4px rgba(16, 24, 40, 0.05), 0 16px 30px -18px rgba(16, 24, 40, 0.38); }',
      '#app [role="table"] > [role="row"]:not(:first-child):hover { filter: brightness(0.985); }',
      // 진행 막대 (단계 칸 · 본딩 순서 블록) 폭이 바뀔 때 매끄럽게
      '#app div[style*="min-width: 108px; height: 62px"] > div[aria-hidden="true"], #app [data-slot] > button > span:nth-child(3) > span { transition: width .5s ease-out; }',
      '@keyframes live-rise { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: none; } }',
      '@keyframes live-fade { from { opacity: 0; } to { opacity: 1; } }',
      '@keyframes live-pop { from { opacity: 0; transform: translateY(14px) scale(0.97); } to { opacity: 1; transform: none; } }',
      '@keyframes live-toast { from { opacity: 0; transform: translate(-50%, 16px); } to { opacity: 1; transform: translate(-50%, 0); } }',
      '@keyframes live-breathe { 0%, 100% { box-shadow: 0 0 0 0 rgba(31, 95, 214, 0); } 50% { box-shadow: 0 0 0 9px rgba(31, 95, 214, 0.14); } }',
      '@keyframes live-ring { 0%, 100% { box-shadow: 0 0 0 2px rgba(31, 95, 214, 0.25); } 50% { box-shadow: 0 0 0 5px rgba(31, 95, 214, 0.16); } }',
      '@keyframes live-shimmer { from { background-position: -140px 0; } to { background-position: calc(100% + 140px) 0; } }',
      '@keyframes live-check { 0% { transform: scale(0.5) rotate(-12deg); opacity: 0.2; } 60% { transform: scale(1.12); opacity: 1; } 100% { transform: none; } }',
      '@keyframes live-dot { 0%, 100% { box-shadow: 0 0 0 0 rgba(18, 163, 109, 0.45); } 50% { box-shadow: 0 0 0 5px rgba(18, 163, 109, 0); } }',
      '@media (prefers-reduced-motion: no-preference) {',
      // 화면을 열면 칸이 위에서부터 차례로 떠오른다 (한 번 — 그 뒤로는 값만 바뀐다)
      '  #app main > * { animation: live-rise .5s cubic-bezier(.2, .7, .2, 1) both; }',
      '  #app main > :nth-child(2) { animation-delay: .06s; } #app main > :nth-child(3) { animation-delay: .12s; }',
      '  #app main > :nth-child(4) { animation-delay: .18s; } #app main > :nth-child(n+5) { animation-delay: .24s; }',
      '  #app div[style*="position: fixed"][style*="rgba(18, 23, 34, 0.45)"] { animation: live-fade .18s ease-out both; }',
      '  #app [role="dialog"][aria-modal="true"], #app [role="alertdialog"] { animation: live-pop .26s cubic-bezier(.2, .8, .2, 1) both; }',
      '  #app [role="status"][style*="position: fixed"] { animation: live-toast .3s cubic-bezier(.2, .8, .2, 1) both; }',
      '  body.live-running ' + hd + ' { animation: live-breathe 2.4s ease-in-out infinite; }',
      '  body.live-done ' + hd + ' > svg { animation: live-check .6s cubic-bezier(.2, .8, .2, 1.2) both; }',
      '  ' + runBlk + ' { animation: live-ring 2.4s ease-in-out infinite; }',
      '  ' + runBlk + ' > span:nth-child(3) > span { background-image: linear-gradient(90deg, transparent 0, rgba(255, 255, 255, 0.6) 50%, transparent 100%) !important;' +
        ' background-size: 140px 100% !important; background-repeat: no-repeat !important; animation: live-shimmer 1.6s linear infinite; }',
      '  #live-badge > span:first-child { animation: live-dot 2.2s ease-in-out infinite; }',
      '}',
      '@media (prefers-reduced-motion: reduce) { #app button, #app a, #app input, #app [data-slot] > button > span:nth-child(3) > span { transition: none !important; } }',
    ].join('\n');
    (document.head || document.documentElement).appendChild(css);
  })();
  // 작업자 화면 · 개발자 모드는 cfg().parts 의 이름을 쓴다 → 그 이름만 바꾼다
  function stpCfg(P) {
    var o = P.cfg;
    if (typeof o !== 'function') return;
    P.cfg = function () {
      var c = o.apply(this, arguments);
      if (c && c.parts && !c.__stp) {
        c.parts.forEach(function (p) { if (STP[p.id]) p.name = STP[p.id]; });
        c.__stp = true;
      }
      return c;
    };
  }
  var FR5_CHIP = { ok: ['ok', '정상'], estop: ['bad', '비상정지'], recover: ['warn', '복구 대기'], disabled: ['bad', '활성화 꺼짐'],
    unreachable: ['bad', '연결 끊김'], nodriver: ['bad', '드라이버 꺼짐'], down: ['bad', '제어 멈춤'], unknown: ['bad', '상태 모름'], bridge: ['warn', '상태 모름'] };
  function fr5Chip(f) { return f ? FR5_CHIP[f.level] || ['bad', f.text || '상태 모름'] : ['warn', '상태 모름']; }
  function jobRunning() { var a = L && L.job && L.job.auto; return !!(a && a.state === 'running'); }

  // ---------------------------------------------------------------- 작업자 화면 (Main)
  // 노즐: 설정 창에서 고르는 칸은 자주 쓰는 20 ~ 24G 만, 나머지는 [직접 입력] — 게이지 숫자로 (예: 25 → 25G, 2026-11-05 사용자: 안지름 mm 대신 G).
  // NZ_ID = 게이지 → 안지름 mm (디스펜싱 니들 일반 규격의 참고 값 — 화면 표시용, 작업 설정·토출 기록에는 «25G» 이름만 남는다).
  // 칸에서 뺀 게이지도 다 있어서 예전 기록·설정(18G · 25G …)도 안지름이 그대로 보인다.
  var NZ_PICK = ['20G', '21G', '22G', '23G', '24G'];
  var NZ_ID = { '14G': 1.54, '15G': 1.36, '16G': 1.19, '17G': 1.07, '18G': 0.84, '19G': 0.69, '20G': 0.6, '21G': 0.51, '22G': 0.41, '23G': 0.33, '24G': 0.31,
    '25G': 0.25, '26G': 0.24, '27G': 0.2, '28G': 0.18, '29G': 0.17, '30G': 0.15, '31G': 0.13, '32G': 0.1, '33G': 0.08, '34G': 0.06 };
  var NZ_MIN = 14, NZ_MAX = 34;
  function nzNum(g) { var m = /^(\d+)G$/.exec(String(g || '')); return m ? m[1] : ''; }
  // 작업자 화면 노즐·압력 설정 창 (시연·실데이터 모두): 고르는 칸은 NZ_PICK 만,
  // [직접 입력] 칸의 글자(dc 는 안지름 idStr)는 게이지 숫자로 읽는다 → g «25G», 안지름은 NZ_ID (지금 값과 같으면 «바뀐 값 없음»)
  function nzCfg(P) {
    var o = P.cfg;
    if (typeof o === 'function') {
      P.cfg = function () {
        var c = o.apply(this, arguments);
        if (c && c.nozzles && !c.__nz) { c.nozzles = NZ_PICK.map(function (g) { return { g: g, id: NZ_ID[g] }; }); c.__nz = true; }
        return c;
      };
    }
    var dv = P.nzDraftVals;
    if (typeof dv === 'function') {
      P.nzDraftVals = function () {
        var v = dv.apply(this, arguments);
        if (v && v.d && v.d.custom) {
          var n = parseInt(String(v.d.idStr || '').replace(/[^0-9.]/g, ''), 10), g = n + 'G';
          if (/^\d+$/.test(String(v.d.idStr || '').trim()) && n >= NZ_MIN && n <= NZ_MAX && NZ_ID[g]) Object.assign(v, { g: g, id: NZ_ID[g], idOk: true });
          else Object.assign(v, { g: '직접', id: NaN, idOk: false });
        }
        return v;
      };
    }
    // 창을 열 때 지금 노즐이 고르는 칸에 없는 게이지(예: 25G)면 [직접 입력]에 그 숫자를 넣어 둔다 (dc 는 안지름을 넣었다)
    var on = P.openNz;
    if (typeof on === 'function') {
      P.openNz = function () {
        var r = on.apply(this, arguments);
        this.setState(function (st) {
          return st.nzDraft && st.nzDraft.custom ? { nzDraft: Object.assign({}, st.nzDraft, { idStr: nzNum(st.nozzle && st.nozzle.g) }) } : null;
        });
        return r;
      };
    }
  }
  // 설정 창 값: [직접 입력] 칸 설명 · 고르면 게이지 숫자 칸 · 잘못 넣었을 때 안내 (시연·실데이터 모두, Main renderVals 에서)
  function nzGaugeVals(comp, v) {
    var n = v.nzd;
    if (!n || !n.nozzles || !n.nozzles.length) return v;
    var s = comp.state, cur = s.nozzle && NZ_PICK.indexOf(s.nozzle.g) < 0 ? nzNum(s.nozzle.g) : '';
    var last = n.nozzles[n.nozzles.length - 1];
    last.sub = cur ? cur + 'G' : '다른 게이지';
    last.pick = function () { comp.nzPatch({ custom: true, g: '직접', idStr: cur }); };
    var dr = s.nzDraft;
    if (dr && dr.custom) {
      var dv = comp.nzDraftVals();
      if (!dv.idOk) { n.msg = String(dr.idStr || '').trim() ? '게이지는 ' + NZ_MIN + ' ~ ' + NZ_MAX + ' 사이 숫자로 넣어 주세요 (예: 25 → 25G).' : '게이지 숫자를 넣어 주세요 (예: 25 → 25G).'; n.msgFg = '#B42318'; }
      else if (/바뀐 값이 없어요/.test(n.msg || '')) n.msg = dv.g + ' · 안지름 약 ' + dv.id.toFixed(2) + ' mm — 바뀐 값이 없어요.';
    }
    return v;
  }
  // 설정 창 다듬기: 노즐 6칸(5 + 직접 입력)은 3칸씩 두 줄, 압력은 − [값] + 만 (자주 쓰는 압력 칩 · 숫자 칸 화살표 빼기),
  // 메모는 실데이터에서는 저장되지 않으니(작업 설정에는 노즐·압력만) 실데이터 화면(body.live-on)에서 숨긴다
  (function nzDialogStyle() {
    var dlg = '#app [aria-labelledby="mn-nz-title"]';
    var css = document.createElement('style');
    css.id = 'live-nz-style';
    css.textContent =
      dlg + ' [role="group"][aria-label="노즐 굵기"] { grid-template-columns: repeat(3, minmax(0, 1fr)) !important; }\n' +
      dlg + ' [role="group"][aria-label="자주 쓰는 압력"] { display: none !important; }\n' +
      dlg + ' input[type="number"] { -moz-appearance: textfield; }\n' +
      dlg + ' input[type="number"]::-webkit-inner-spin-button, ' + dlg + ' input[type="number"]::-webkit-outer-spin-button { -webkit-appearance: none; margin: 0; }\n' +
      'body.live-on ' + dlg + ' label:has(> input[type="text"]) { display: none !important; }\n' +
      // [직접 입력] 칸: «안지름 [ ] mm» → «게이지 [ ] G» (dc 글자는 고정이라 0 크기로 감추고 붙인다 — 값은 nzCfg 가 게이지로 읽음)
      dlg + ' label:has(> input[aria-label="노즐 안지름 (mm)"]) > span:first-child { font-size: 0 !important; }\n' +
      dlg + ' label:has(> input[aria-label="노즐 안지름 (mm)"]) > span:first-child::before { content: "게이지"; font-size: 15px; }\n' +
      dlg + ' label:has(> input[aria-label="노즐 안지름 (mm)"]) > input { width: 96px !important; text-align: center; }\n' +
      dlg + ' label:has(> input[aria-label="노즐 안지름 (mm)"]) > span:last-child { font-size: 0 !important; }\n' +
      dlg + ' label:has(> input[aria-label="노즐 안지름 (mm)"]) > span:last-child::after { content: "G"; font-size: 18px; font-weight: 700; color: #121722; }\n' +
      // [저장하고 기록] → [저장] (dc 버튼 글자는 고정이라 글자를 0 크기로 감추고 «저장»을 붙인다 — 맨 아래 줄의 마지막 버튼)
      dlg + ' > div:last-child > button:last-child { font-size: 0 !important; }\n' +
      dlg + ' > div:last-child > button:last-child::after { content: "저장"; font-size: 17px; }\n' +
      // 작업자 화면 머리 칸: [다시 시작 · 촬영부터]가 «중단된 작업 리포트» 버튼 자리를 빌릴 때 문서 그림 숨김 (mainVals · renderVals 참고)
      'body.live-restart-act #app button[data-rep-act] > svg { display: none; }\n' +
      // 위 PC 카드 한 줄: dc 는 «CPU · 메모리 · 저장공간»(«저장공간»은 고정 글자)이라 잘려 «…»로 끝났다 → 글자를 감추고 «CPU · 메모리»만 (cardSubs 가 --live-pc-sub 에)
      // (dc-runtime 이 링크 주소를 «#/Status»로 바꿔 그린다 — 둘 다)
      '#app a:is([href="#/Status"], [href="Status.dc.html"]) > div:nth-child(2) > div:last-child { font-size: 0 !important; }\n' +
      '#app a:is([href="#/Status"], [href="Status.dc.html"]) > div:nth-child(2) > div:last-child::before { content: var(--live-pc-sub, ""); font-size: 13px; }\n' +
      // 위 네 카드(카메라 · 로봇팔 · PC · 노즐·압력)의 제목 줄 = [이름][상태 칩] 을 늘 한 줄로 — 칩이 길어도 다음 줄로 내려가지 않고 칩 글자만 «…»
      '#app div[style*="minmax(min(300px, 100%)"] > * > div:nth-child(2) > div:first-child { flex-wrap: nowrap !important; min-width: 0; }\n' +
      '#app div[style*="minmax(min(300px, 100%)"] > * > div:nth-child(2) > div:first-child > span:first-child { flex: none; }\n' +
      '#app div[style*="minmax(min(300px, 100%)"] > * > div:nth-child(2) > div:first-child > span:last-child { min-width: 0; overflow: hidden; text-overflow: ellipsis; }\n';
    (document.head || document.documentElement).appendChild(css);
  })();
  // 위 카드 한 줄 설명 줄이기 (2026-11-05 사용자 «저 내용 필요 없어» — 잘려서 «…»로 끝나던 것): 노즐·압력은 «(1.8 bar)» 빼기, PC 는 «저장공간» 빼기
  function cardSubs(v) {
    if (v.nz && v.nz.sub) v.nz.sub = String(v.nz.sub).replace(/\s*\([\d.]+\s*bar\)\s*$/, '');
    // 노즐 칩이 길면(«작업에 사용 중») 제목 줄에서 밀려 다음 줄로 내려가 다른 카드와 칩 자리가 달라졌다 → 짧게 (오른쪽에 «작업 중»이 따로 있다)
    if (v.nz && v.nz.chip) v.nz = Object.assign({}, v.nz, { chip: { '작업에 사용 중': '사용 중', '토출 끔 (설정)': '토출 끔' }[v.nz.chip] || v.nz.chip });
    if (v.pcv && document.documentElement) document.documentElement.style.setProperty('--live-pc-sub', JSON.stringify('CPU ' + v.pcv.cpu + ' · 메모리 ' + v.pcv.mem));
    return v;
  }
  function nzGauge(id) { return Object.keys(NZ_ID).filter(function (k) { return Math.abs(NZ_ID[k] - id) < 0.005; })[0] || ''; }
  // 작업 설정의 노즐 이름 → { g, id }. 직접 입력은 «ID 0.38mm»로 저장된다 → g '직접'(화면에 «직접 입력»), 아는 게이지 안지름이면 그 게이지
  function nzOf(name) {
    var g = String(name || '');
    if (NZ_ID[g]) return { g: g, id: NZ_ID[g] };
    var m = /^ID\s*([\d.]+)\s*mm$/i.exec(g);
    if (m) { var id = parseFloat(m[1]); return { g: nzGauge(id) || '직접', id: id }; }
    return { g: g || '—', id: 0 };
  }

  // 예상 시간 = 서버 live.py est30 — 기록 파일의 최근 30일 성공한 것의 평균, 초 단위 올림 (2026-11-05 사용자). 부품마다
  // estCap(촬영) · estReg(정합 — 지금 정합 모드 기준: 부품×모드 → 모드 전체 → 전체) · estPost(검증) · est(본딩).
  // 단계 칸(c.cap · c.reg · c.post)은 지금 하는 부품, 작업이 없으면 고른 부품들의 평균
  function applyEst(c, comp) {
    var e = L && L.est;
    if (!e) return;
    var up = function (x) { return x == null || !isFinite(x) ? null : Math.ceil(x); };
    var ST = (L.ctl && L.ctl.settings) || {};
    var modeOf = function (no) { return ST.algo === 'none' ? 'Origin' : ST.algo === 'c8' && no !== 2 && no !== 3 ? 'Precise' : 'Swift'; };   // ctl.job_body 와 같게
    var cap = up(e.capture) || 30;
    c.cap.est = ST.algo === 'none' ? 0 : cap;
    c.warmTotal = e.warm_total || 600;
    c.parts.forEach(function (p) {
      var no = PART_NO[p.id], k = String(no), m = modeOf(no);
      var v = e.run && e.run[k];
      if (v) p.est = up(v);
      p.estCap = m === 'Origin' ? 0 : cap;
      p.estReg = m === 'Origin' ? 0 : up((e.align_by && e.align_by[k] && e.align_by[k][m]) || (e.align_mode && e.align_mode[m]) || e.align) || 35;
      p.estPost = up((e.verify_by && e.verify_by[k]) || e.verify) || 15;
      // 평균에 쓴 기록 수 (늦어질 때 실시간으로 평균에 넣는 무게 — fillSteps)
      var N = e.n || {};
      p.nCap = N.capture || 0;
      p.nReg = (N.align_by && N.align_by[k] && N.align_by[k][m]) || (N.align_mode && N.align_mode[m]) || N.align || 0;
      p.nPost = (N.verify_by && N.verify_by[k]) || N.verify || 0;
      p.nBond = (N.run && N.run[k]) || 0;
    });
    var ids = [];
    var J = comp ? activeJob(comp) : null;
    if (J && J.Q) ids = [PID[J.Q.parts[Math.min(J.Q.idx, J.Q.parts.length - 1)]]];
    else if (J && J.A) ids = [J.A.part_id || 'frame'];
    else if (comp) ids = (comp.state.sched || []).slice();
    var ps = ids.map(function (id) { return c.parts.filter(function (p) { return p.id === id; })[0]; }).filter(Boolean);
    var avg = function (key, d) { return ps.length ? Math.ceil(ps.reduce(function (a, p) { return a + (p[key] || 0); }, 0) / ps.length) : d; };
    c.reg.est = avg('estReg', ST.algo === 'none' ? 0 : up(e.align) || 35);
    c.post.est = avg('estPost', up(e.verify) || 15);
  }

  // 실데이터 → 작업자 화면의 state (원래 시뮬레이션이 만들던 필드 그대로)
  // 작업은 둘 중 하나로 보인다: 이 화면에서 시작한 «본딩 순서» 작업 (L.ctl.job, 부품 여러 개) 또는 이 화면 밖(서버가 이어받은 것 등)에서 시작한 연속 작업 하나 (L.job.auto).
  // 끝나거나 멈춘 작업은 부품을 다시 고르면(comp.__dismissed) 화면에서 내려가고, 고른 부품(state.sched)은 이 화면에만 있다.
  var PID = { 1: 'frame', 2: 'speakerL', 3: 'speakerR', 4: 'templeL', 5: 'templeR' };
  var STEP_NAMES = ['촬영', '정합', '검증', '본딩'];
  var STEP_OF = { capture: '촬영', correct: '정합', approve: '승인', verify: '검증', run: '로봇 실행' };
  // 정합 모드 이름 (2026-11-05 사용자 지정 — 내부 값 none · ag · c8 은 그대로): 정밀도 낮음 → 높음
  var MODE = {
    none: { n: 'Origin', d: '정합 없음 · CAD 경로 그대로' },
    ag: { n: 'Swift', d: '빠른 정합 · 경로당 약 10초' },
    c8: { n: 'Precise', d: '정밀 정합 · 스캔당 처음 약 3분 (같은 스캔의 다른 경로는 약 30초)' },
  };
  var MODE_GUIDE = '정밀도가 높을수록 경로가 실제 부품에 더 정확히 맞지만, 정합에 시간이 더 걸려요.';
  var ALGO_NAME = { none: 'Origin — ' + MODE.none.d, ag: 'Swift — ' + MODE.ag.d, c8: 'Precise — ' + MODE.c8.d };
  function modeName(algo) { return (MODE[algo] || {}).n || algo || ''; }
  // 엔진 기록의 mode (none/raw · bend · C11) → 이름
  function modeOfRun(m) { return m === 'C11' || m === 'c8' ? 'Precise' : m === 'bend' || m === 'ag' ? 'Swift' : m === 'none' || m === 'raw' ? 'Origin' : m || ''; }
  var SAFETY = '\n\n· 로봇이 지그 위(카메라 시야)에 있지 않은지\n· 지그·로봇 주변에 사람과 물건이 없는지\n· 비상정지 버튼이 손 닿는 곳에 있는지\n\n확인했으면 «확인».';

  function day0ms() { var d = new Date(); d.setHours(0, 0, 0, 0); return d.getTime(); }
  function activeJob(comp) {
    var Q = L && L.ctl && L.ctl.job;
    if (Q && Q.state !== 'canceled' && toClient(Q.started) >= day0ms() && comp.__dismissed !== Q.id) return { Q: Q };
    var A = L && L.job && L.job.auto;
    if (A && A.today && comp.__dismissed !== A.id && !(Q && Q.autos && Q.autos.some(function (x) { return x.auto === A.id; }))) return { A: A };
    return null;
  }

  // 엔진 연속 작업 하나(A) → 단계 4칸 값
  function fillSteps(s, A, pid, c, comp) {
    var g = A.groups || [];
    var st = function (i) { return (g[i] || {}).status || 'wait'; };
    var fin = function (i) { return st(i) === 'done' || st(i) === 'skip'; };
    var drift = A.state === 'running' ? Math.max(0, (Date.now() - at) / 1000) : 0;
    s.el = [0, 1, 2, 3].map(function (i) { return ((g[i] || {}).el || 0) + (st(i) === 'run' ? drift : 0); });
    s.cyc = s.el.reduce(function (a, b) { return a + b; }, 0);
    s.step = A.step || 0;
    s.runAt = toClient(A.seg_started || A.started);
    var part = comp.part(pid);
    var est = [c.cap.est, c.reg.est, c.post.est, part.est];
    // 예상보다 오래 걸리면 지금 걸린 시간을 평균에 실시간으로 넣어 예상을 늘린다: (평균 × 기록 수 + 지금) ÷ (기록 수 + 1), 올림
    // (2026-11-06 사용자). 끝나면 서버(est30, 30초마다)가 그 기록까지 넣은 새 평균을 보낸다. 단계 칸 · 남은 시간 · 블록이 모두 이 값
    var ns = [part.nCap, part.nReg, part.nPost, part.nBond];
    est = est.map(function (e, i) {
      var x = s.el[i] || 0, n = ns[i] || 0;
      return e > 0 && x > e ? Math.ceil((e * n + x) / (n + 1)) : e;
    });
    c.cap.est = est[0]; c.reg.est = est[1]; c.post.est = est[2];
    part.estCap = est[0]; part.estReg = est[1]; part.estPost = est[2]; part.est = est[3];
    var tp = function (i) { return easeProg(s.el[i], est[i]); };
    s.capP = fin(0) ? 1 : st(0) === 'run' || st(0) === 'fail' || st(0) === 'stop' ? tp(0) : 0;
    s.reg[pid] = { p: fin(1) || st(1) === 'fail' ? 1 : st(1) === 'run' || st(1) === 'stop' ? tp(1) : 0, res: st(1) === 'fail' ? 'fail' : fin(1) ? 'ok' : '' };
    s.regQ = st(1) === 'run' ? [pid] : [];
    s.postP = fin(2) ? 1 : st(2) === 'run' || st(2) === 'stop' || st(2) === 'fail' ? tp(2) : 0;
    // 본딩도 시간으로만 (예전엔 «지금 몇 번째 구간»에 묶어 구간이 길면 막대가 멈췄다가 다음 구간에서 훅 뛰었다 — 2026-11-06 사용자)
    var bp = tp(3);
    s.bondP = fin(3) ? 1 : st(3) === 'run' || st(3) === 'stop' || st(3) === 'fail' ? bp : 0;
    s.bondEl = [s.el[3]];
    return st;
  }

  // 진행 막대 = 걸린 시간 / 예상 시간 — 85% 까지는 시간 그대로, 그 뒤로는 99% 쪽으로 천천히 다가간다 (예상보다 오래 걸려도 멈추지 않게,
  // 예상보다 빨리 끝나면 끝날 때 100%). 단계 칸 · 남은 시간 · 본딩 순서 블록이 모두 이것으로 — 글자(«19초 / 1분 15초»)와 맞게 (2026-11-06 사용자)
  function easeProg(el, est) {
    var e = Math.max(1, est || 0), x = Math.max(0, el || 0), k = 0.85;
    if (x <= k * e) return x / e;
    return Math.min(0.99, k + (0.99 - k) * (1 - Math.exp(-(x - k * e) / (0.25 * e))));
  }

  // 로봇 실행 한 줄(live.py slim_runs 모양) → 작업자 화면의 작업 기록 한 줄 (dc 의 jobs 모양 — 작업 기록 · 리포트)
  function runJob(r, i) {
    var pid = r.part_id || 'frame';
    var d = r.ended && r.started ? Math.round((r.ended - r.started) * 10) / 10 : 0;
    var ok = r.state === 'done';
    var ts = toClient(r.started);
    var z = nzOf(r.nozzle);
    return { rid: r.rid, img: r.img, pcd: r.pcd, no: i + 1, ts: ts, bondAt: ts, end: toClient(r.ended || r.started), g: z.g, gid: z.id,
      p: r.pressure_kpa != null ? r.pressure_kpa : '—', parts: [{ id: pid, dur: d, st: ok ? 'done' : 'stop' }], result: ok ? 'done' : 'stopped', cyc: d,
      // 리포트 «구분»: 성공 · 중단(작업자가 멈춤 / 실행 중 멈춤) · 실패 (dc 는 done / stop 둘뿐)
      res: ok ? 'ok' : r.status === 'INTERRUPTED' || r.state === 'stopped' || r.state === 'canceled' ? 'stop' : 'fail',
      note: ok ? (r.p95 != null ? '경로 오차 p95 ' + r.p95.toFixed(2) + ' mm' : '') : (r.status || '실패') + (r.detail ? ' · ' + r.detail : '') };
  }

  // ---- 작업 리포트 «날짜» = 직접 고른 기간 (2026-11-05 사용자 요청 — 예전 «전체 기록» 자리, dc 의 범위 이름 'all' 을 그대로 쓴다).
  // 실데이터의 작업 기록(L.runs)은 오늘 것뿐이라, 기간을 고르면 엔진의 전체 토출 기록(GET /api/runs)을 받아 작업 기록 모양으로 바꿔 쓴다.
  var KPA = { kPa: 1, MPa: 1000, bar: 100, psi: 6.894757 };
  var PERIOD = { t: 0, jobs: null, loading: false, err: '' };
  function slimRun(r) {                                  // engine.runs 한 줄 → live.py slim_runs 와 같은 모양
    var e = r.error_mm || {};
    var p = parseFloat(r.pressure);
    return { rid: r.rid, part: r.part, part_id: PID[r.part], started: r.started, ended: r.ended, state: r.state, status: r.status, detail: r.detail,
      dispense: r.dispense, nozzle: r.nozzle, pressure_kpa: isFinite(p) ? Math.round(p * (KPA[r.pressure_unit || 'kPa'] || 1) * 10) / 10 : null,
      p95: e.p95_abs, max: e.max_abs, img: !!r.has_image2d, pcd: !!r.has_scan };
  }
  function loadPeriodRuns(comp) {
    if (PERIOD.loading || (PERIOD.jobs && Date.now() - PERIOD.t < 30000)) return;
    PERIOD.loading = true;
    fetch('api/runs', { cache: 'no-store' }).then(function (r) { if (!r.ok) throw new Error('응답 ' + r.status); return r.json(); })
      .then(function (d) {
        var rows = (d.runs || []).filter(function (r) { return r.started; }).sort(function (a, b) { return a.started - b.started; });
        PERIOD.jobs = rows.map(function (r, i) { return runJob(slimRun(r), i); });
        PERIOD.err = '';
      })
      .catch(function (e) { PERIOD.err = e.message; })
      .then(function () { PERIOD.loading = false; PERIOD.t = Date.now(); comp.setState({ repPeriodT: PERIOD.t }); });
  }
  function ymdOf(ms) { var d = new Date(ms); return d.getFullYear() + '-' + pad2(d.getMonth() + 1) + '-' + pad2(d.getDate()); }
  function dayMs(ymd, end) { var a = String(ymd || '').split('-').map(Number); return new Date(a[0], a[1] - 1, a[2], end ? 23 : 0, end ? 59 : 0, end ? 59 : 0, end ? 999 : 0).getTime(); }
  // 고른 기간 (기본: 최근 7일 — 오늘 포함)
  function repPeriod(s) {
    var to = s.repDayTo || ymdOf(s.now || Date.now());                 // (repFrom 은 dc 가 «어디서 열었나»로 쓴다 — 이름을 따로)
    var from = s.repDayFrom || ymdOf(dayMs(to) - 6 * 86400000);
    if (from > to) { var x = from; from = to; to = x; }
    return { from: from, to: to, a: dayMs(from), b: dayMs(to, true) };
  }
  // 기간 안의 작업 (실데이터는 전체 토출 기록, 시연은 화면의 작업 기록) — 다시 번호를 1부터
  function periodJobs(comp) {
    var s = comp.state, P = repPeriod(s);
    var src = isLive() ? PERIOD.jobs || [] : s.jobs || [];
    return src.filter(function (j) { var t = j.bondAt || j.ts; return t >= P.a && t <= P.b; })
      .map(function (j, i) { return Object.assign({}, j, { no: i + 1 }); });
  }

  function mainState(comp) {
    var c = comp.cfg();
    var s = { run: [], step: 0, el: [0, 0, 0, 0], cyc: 0, capP: 0, reg: {}, regQ: [], postP: 0, bondIdx: 0, bondP: 0,
      phase: 'idle', failPart: '', retry: false, hadFail: false, doneAt: 0,
      jobs: [], nzRecs: [], jobSeq: 0, runNo: 0, runAt: 0, runNz: null, bondEl: [] };
    if (!L) return Object.assign(s, { cam: 'warming', warm: 0, robot: 'ready' });
    applyEst(c, comp);
    var cam = L.camera;
    s.cam = cam && cam.state !== 'warming' && cam.state !== 'off' ? 'ready' : 'warming';
    s.warm = cam ? (cam.state === 'off' ? 0 : cam.warm) : 0;
    s.robot = L.fr5 && L.fr5.level === 'ok' ? 'ready' : 'estop';

    // 노즐 · 압력: 이 화면의 작업 설정 값 (없으면 엔진 토출 기록의 마지막 값)
    var ST = L.ctl && L.ctl.settings;
    var dl = L.job && L.job.disp_last;
    if (ST && ST.nozzle) { s.nozzle = nzOf(ST.nozzle); s.pressure = ST.pressure; }
    else { s.nozzle = dl && dl.nozzle ? nzOf(dl.nozzle) : { g: '기록 없음', id: 0 }; s.pressure = dl && dl.pressure_kpa != null ? dl.pressure_kpa : '—'; }

    // 오늘 실행 기록 → 작업 기록 · 노즐·압력 기록 · 리포트
    (L.runs || []).forEach(function (r, i) {
      var j = runJob(r, i);
      var pid = r.part_id || 'frame';
      var ok = r.state === 'done';
      var ts = j.ts, p = j.p, z = { g: j.g, id: j.gid };
      s.jobs.push(j);
      // 실데이터의 이 표는 로봇 실행 기록(runs.jsonl)이라 dc 의 «작업 시작»만으로는 구분이 없다 → 실행 결과(res)로 구분
      var res = ok ? 'ok' : r.status === 'INTERRUPTED' || r.state === 'stopped' || r.state === 'canceled' ? 'stop' : 'fail';
      s.nzRecs.push({ ts: ts, kind: 'job', res: res, g: z.g, id: z.id, p: p, dur: j.cyc,     // dur = 본딩(로봇 실행) 시간 — 표의 «본딩 시간» 칸
        note: 'path' + r.part + ' ' + partName(pid) + (r.dispense === false ? ' · 토출 끔' : '') +
          (ok ? '' : ' · ' + (RUN_TXT[r.status] || r.status || '실패') + (r.detail ? ' (' + r.detail + ')' : '')) });
    });
    s.jobSeq = s.jobs.length;
    // 노즐·압력을 바꾼 기록 (작업 화면 · 작업 설정 · 개발자 모드 어디서 바꿔도 서버가 남김 — SSD logs/nozzle_pressure.jsonl)
    (L.ctl && L.ctl.nz || []).forEach(function (r) {
      var z = nzOf(r.nozzle);
      var parts = r.kind === 'set' ? [r.prev_nozzle !== r.nozzle ? '노즐 ' + (r.prev_nozzle || '—') + ' → ' + r.nozzle : '',
        r.prev_pressure !== r.pressure ? '압력 ' + (r.prev_pressure == null ? '—' : r.prev_pressure) + ' → ' + r.pressure + ' kPa' : ''].filter(Boolean) : ['값 확인'];
      if (r.note) parts.push(r.note);
      s.nzRecs.push({ ts: toClient(r.ts), kind: r.kind === 'set' ? 'set' : 'check', g: z.g, id: z.id, p: r.pressure, note: parts.join(' · ') });
    });
    s.nzRecs.sort(function (a, b) { return a.ts - b.ts; });

    var J = activeJob(comp);
    if (!J) return s;                                     // 작업 없음: 고른 부품(sched)은 화면에 있는 그대로
    var A = L.job && L.job.auto;
    var st;
    if (J.Q) {
      var Q = J.Q;
      var idx = Math.min(Q.idx, Q.parts.length - 1);
      var cur = Q.autos[idx] || {};
      var pid = PID[Q.parts[idx]];
      s.sched = Q.parts.map(function (n) { return PID[n]; });
      s.run = [pid];
      var Acur = A && cur.auto && A.id === cur.auto ? A : null;
      if (Acur) st = fillSteps(s, Acur, pid, c, comp);
      s.cyc = Math.max(0, ((Q.state === 'running' ? Date.now() : toClient(Q.ended || Q.started)) - toClient(Q.started)) / 1000);
      s.runAt = toClient(Q.started);
      s.runNz = Object.assign(nzOf(Q.settings.nozzle), { p: Q.settings.pressure });
      if (Q.state === 'running') s.phase = 'running';
      else if (Q.state === 'done') { s.phase = 'done'; s.step = 3; s.bondP = 1; s.doneAt = toClient(Q.ended); s.reg[pid] = { p: 1, res: 'ok' }; }
      else if (Q.state === 'failed' && st && st(1) === 'fail' && !Q.stopping) { s.phase = 'failed'; s.step = 1; s.hadFail = true; }   // [정지]로 멈춘 것은 «정지됨»
      else s.phase = 'stopped';
    } else {
      var A1 = J.A;
      var pid1 = A1.part_id || 'frame';
      s.sched = [pid1];
      s.run = [pid1];
      st = fillSteps(s, A1, pid1, c, comp);
      s.runNz = Object.assign(A1.nozzle ? nzOf(A1.nozzle) : { g: s.nozzle && s.nozzle.g, id: s.nozzle ? s.nozzle.id : 0 }, { p: A1.pressure_kpa });
      if (A1.state === 'running') s.phase = 'running';
      else if (A1.state === 'done') { s.phase = 'done'; s.step = 3; s.doneAt = toClient(A1.ended); s.bondP = 1; }
      else if (A1.state === 'failed' && st(1) === 'fail') { s.phase = 'failed'; s.step = 1; s.hadFail = true; }
      else s.phase = 'stopped';
    }
    s.runNo = s.jobSeq + 1;
    return s;
  }

  function finishHd(hd) {
    var tones = { blue: ['#EAF1FE', '#1F5FD6'], green: ['#E5F4EC', '#0B7A55'], amber: ['#FFF1DB', '#A15C00'], red: ['#FDECEA', '#B42318'] };
    hd.iconBg = tones[hd.tone][0];
    hd.iconFg = tones[hd.tone][1];
    hd.timeFg = hd.tone === 'red' ? '#B42318' : '#121722';
    hd.border = hd.tone === 'red' ? '1.5px solid #E3A8A3' : '1px solid #E2E7EE';
    return hd;
  }
  var mmss = function (v) { var x = Math.max(0, Math.ceil(v - 0.001)); return Math.floor(x / 60) + ':' + pad2(x % 60); };

  // 시작을 막는 이유 (엔진 검사 + 이 화면의 조작) — 비면 시작할 수 있다
  function startBlock() {
    if (!fresh()) return '실데이터가 끊겨 있어요';
    var J = L.job || {};
    var C = L.ctl || {};
    if (J.enabled === false) return '로봇 실행이 꺼져 있어요 (작업 공간 ~/aiglass_ws 없음)';
    if (C.purge && (C.purge.state === 'starting' || C.purge.state === 'on')) return '본딩 토출 중이에요';
    if (C.test && C.test.state === 'running') return '토출 테스트 중이에요';
    if (restartActive('robot') || restartActive('camera')) return '드라이버를 다시 시작하는 중이에요';
    if (robotManual()) return MANUAL_MSG;
    if (J.busy) return '다른 작업 중이에요 (' + J.busy.name + ')';
    if (J.block && J.block.length) return J.block.join(' · ');
    return '';
  }
  // 멈춘 작업을 이어 할 수 있나 → {from: 단계 이름} 또는 null
  function resumable(comp) {
    var J = activeJob(comp);
    if (!J) return null;
    if (J.Q) {
      if (['paused', 'failed', 'stopped'].indexOf(J.Q.state) < 0) return null;
      var A = L.job && L.job.auto;
      var cur = J.Q.autos[J.Q.idx] || {};
      var from = A && A.id === cur.auto && A.resume ? STEP_OF[A.resume] || A.resume : '처음';
      return { from: from, part: J.Q.parts[J.Q.idx], paused: J.Q.state === 'paused', msg: J.Q.msg };
    }
    return null;                                        // 이 화면 밖에서 시작한 작업은 이어 하지 않는다
  }
  // 엔진의 확인 대기 문구 «확인할 것 — 최대 이동 2.22 mm (2.0 mm 넘음). 3D 로 보고 괜찮으면 «재시작»» → «최대 이동 2.22 mm (2.0 mm 넘음)»
  function warnText(msg) {
    return String(msg || '').replace(/^확인할 것\s*[—-]\s*/, '').replace(/\.?\s*3D ?로 보고.*$/, '') || '확인할 것이 있어요';
  }
  // 이어 하면 남는 부품 수 (지금 부품 포함)
  function resumeLeft(comp) {
    var J = activeJob(comp);
    return J && J.Q ? J.Q.parts.length - Math.min(J.Q.idx, J.Q.parts.length - 1) : 1;
  }

  function setRowsLive(comp, locked) {
    var ST = (L && L.ctl && L.ctl.settings) || {};
    var noop = function () {};
    var save = function (patch) { saveSettings(comp, patch); };
    var opt = function (list, cur, key) {
      return list.map(function (o) {
        var on = o.id === cur;
        var patch = {};
        patch[key] = o.id;
        return { t: o.t, on: on, w: on ? 700 : 500, bg: on ? '#FFFFFF' : 'transparent', fg: on ? '#1748A8' : '#4A5565', shadow: on ? '0 1px 2px rgba(16, 24, 40, 0.14)' : 'none', pick: function () { if (!locked) save(patch); } };
      });
    };
    var chipOn = locked ? { chip: '작업 중 잠김', chipBg: '#F0F2F5', chipFg: '#4A5565', icon: 'M7 11V8a5 5 0 0 1 10 0v3M6 11h12v9H6z' }
      : { chip: '변경 가능', chipBg: '#EAF1FE', chipFg: '#1748A8', icon: 'M5 12.5l4.2 4.2L19 7' };
    var base = { isEnum: false, isNum: false, opts: [], dec: noop, inc: noop, decOff: true, incOff: true, decLabel: '', incLabel: '' };
    return [
      Object.assign({}, base, chipOn, { name: '정합 모드', v: (ALGO_NAME[ST.algo] || ST.algo) + (ST.algo === 'c8' ? ' · 스피커(path2·3)는 Swift 로' : ''), isEnum: !locked,
        opts: opt([{ id: 'none', t: 'Origin' }, { id: 'ag', t: 'Swift' }, { id: 'c8', t: 'Precise' }], ST.algo, 'algo') }),
      Object.assign({}, base, { name: '정밀도와 시간', v: MODE_GUIDE + ' Origin 은 촬영·정합 없이 바로 · Swift 경로당 약 10초 · Precise 스캔당 처음 약 3분.', chip: '안내', chipBg: '#EAF1FE', chipFg: '#1748A8', icon: 'M12 3.5a8.5 8.5 0 1 0 0 17a8.5 8.5 0 1 0 0-17zM12 7.5V12l3 2' }),
      Object.assign({}, base, chipOn, { name: '촬영 장수', v: ST.fuse + '장' + (ST.fuse > 1 ? ' 합치기' : ' (E1)'), isEnum: !locked,
        opts: opt([{ id: 1, t: '1장' }, { id: 2, t: '2장' }, { id: 3, t: '3장' }], ST.fuse, 'fuse') }),
      // «TCP · 속도»(통일 / 내 설정) · «노즐 TCP 높이» 줄은 2026-11-05 사용자 요청으로 뺌 — 값(label_set 기본 default · tcp_z_mm 기본 6.5 mm)은
      // 작업 설정에 그대로 남아 작업 시작 때 쓰인다

      Object.assign({}, base, chipOn, { name: '디스펜서', v: ST.dispense ? '토출 — 로봇이 움직이며 접착제를 토출' : '토출 없이 경로만', isEnum: !locked,
        opts: opt([{ id: true, t: '토출' }, { id: false, t: '토출 없이' }], ST.dispense, 'dispense') }),
      // 노즐 · 토출 압력 (2026-11-05 사용자 «작업 설정에서 노즐 크기 · 압력 입력») — 작업 화면 [노즐 · 압력]과 같은 값, 바꾸면 기록에 남는다
      Object.assign({}, base, chipOn, { name: '노즐', v: (ST.nozzle || '—') + (nzOf(ST.nozzle).id ? ' · 안지름 ' + nzOf(ST.nozzle).id.toFixed(2) + ' mm' : ''), isEnum: !locked,
        opts: opt(comp.cfg().nozzles.map(function (z) { return { id: z.g, t: z.g }; }), ST.nozzle, 'nozzle') }),
      Object.assign({}, base, chipOn, { name: '토출 압력', v: curPressure() == null ? '—' : curPressure() + ' kPa' + (pDraft.v != null ? ' · 저장 중' : ''), isNum: !locked,
        dec: function () { if (!locked) stepPressureLive(comp, -10); }, inc: function () { if (!locked) stepPressureLive(comp, 10); },
        decOff: locked || !(curPressure() > 50), incOff: locked || !(curPressure() < 700), decLabel: '압력 10 kPa 낮추기', incLabel: '압력 10 kPa 높이기' }),
      Object.assign({}, base, { name: '정합 합격 기준', v: '최대 이동 5 mm 이하 · 2 mm 넘으면 멈추고 확인', chip: '고정', chipBg: '#F0F2F5', chipFg: '#4A5565', icon: 'M7 11V8a5 5 0 0 1 10 0v3M6 11h12v9H6z' }),
    ];
  }

  // 압력 ± 단추: 누를 때마다 저장하지 않고 마지막으로 누르고 1.2초 뒤 한 번 (10 kPa 마다 기록이 쌓이지 않게)
  var pDraft = { v: null, t: 0 };
  function curPressure() {
    var ST = L && L.ctl && L.ctl.settings;
    return pDraft.v != null ? pDraft.v : ST && ST.pressure != null ? Number(ST.pressure) : null;
  }
  function stepPressureLive(comp, d) {
    var cur = curPressure();
    if (cur == null || !isFinite(cur)) return;
    var nv = Math.max(50, Math.min(700, Math.round(cur + d)));
    if (nv === cur) return;
    pDraft.v = nv;
    clearTimeout(pDraft.t);
    comp.setState({ now: Date.now() });
    pDraft.t = setTimeout(function () { var x = pDraft.v; pDraft.v = null; if (x != null) saveSettings(comp, { pressure: x }); }, 1200);
  }
  function stepNozzleLive(comp, d, list) {
    var ST = L && L.ctl && L.ctl.settings;
    if (!ST || !list || !list.length) return;
    var i = -1;
    list.forEach(function (z, k) { if (z.g === ST.nozzle) i = k; });
    var j = Math.max(0, Math.min(list.length - 1, (i < 0 ? 3 : i) + d));
    if (list[j].g !== ST.nozzle) saveSettings(comp, { nozzle: list[j].g });
  }
  // 개발자 모드도 같은 노즐 · 압력 (로그 «노즐=22G(0.41mm) 압력=180kPa» 와 본딩 탭 칸)
  function syncDbgNz(comp) {
    var ST = L && L.ctl && L.ctl.settings;
    if (!ST || !ST.nozzle) return;
    var s = comp.state, pv = curPressure(), z = nzOf(ST.nozzle);
    if (!s.nozzle || s.nozzle.g !== z.g || s.pressure !== pv) comp.setState({ nozzle: { g: z.g, id: z.id || 0 }, pressure: pv });
  }

  function saveSettings(comp, patch) {
    var shown = {};
    Object.keys(patch).forEach(function (k) { if (k.charAt(0) !== '_') shown[k] = patch[k]; });
    if (L && L.ctl && L.ctl.settings) Object.assign(L.ctl.settings, shown);   // 바로 보이게 (다음 갱신 때 서버 값으로) — _note 같은 메모는 빼고
    comp.setState({ now: Date.now() });
    return post('settings', patch).then(function () { toast(comp, '작업 설정을 저장했어요 · 다음 작업부터 써요'); })
      .catch(function (e) { toast(comp, '설정을 저장하지 못했어요 · ' + e.message, 7000); });
  }

  function mainVals(comp, v) {
    var s = comp.state;
    var ic = v.ic || {};
    var JOB = L ? activeJob(comp) : null;
    var Q = JOB && JOB.Q;
    var A = L && L.job && L.job.auto;
    if (Q) A = A && Q.autos[Math.min(Q.idx, Q.parts.length - 1)] && A.id === Q.autos[Math.min(Q.idx, Q.parts.length - 1)].auto ? A : null;
    else A = JOB && JOB.A;
    var f = L && L.fr5;
    var cam = L && L.camera;
    var LJ = L && L.job;
    var ST = (L && L.ctl && L.ctl.settings) || {};
    var block = L ? startBlock() : '';
    var RS = resumable(comp);
    // [정지]로 멈춘 본딩 순서 작업 (2026-11-05 사용자 «정지 → 홈 복귀 버튼 → 홈으로 → 작업 처음 화면»): 아래 버튼이 [홈 복귀]가 되고,
    // 홈 복귀가 성공하면 서버(ctl.py fr5 reset)가 그 작업을 정리해 처음 화면으로 돌아온다. [처음 화면으로] = 홈 복귀 없이 정리.
    var HM = L && L.ctl && L.ctl.home;
    var US = !!(Q && Q.stopping && s.phase === 'stopped');
    var homing = !!(US && HM && HM.state === 'running');
    var homeFail = !!(US && HM && HM.reset && HM.job === Q.id && HM.state === 'failed');
    var homeBlk = !US || homing ? '' : !fresh() ? '실데이터가 끊겨 있어요' : ((f && f.block) || []).join(' · ');
    var n = Q ? Q.parts.length : 1;
    var qi = Q ? Math.min(Q.idx, n - 1) : 0;
    var nzTxt = (s.nozzle && s.nozzle.g ? '노즐 ' + s.nozzle.g : '') + (s.pressure != null ? ' · ' + s.pressure + ' kPa' : '');
    var c = comp.cfg();
    // 부품 하나 전체(촬영 → 정합 → 검증 → 본딩) 예상 — 부품별 30일 평균 (applyEst), 없으면 단계 칸 값
    var fullEst = function (pid) {
      var p = comp.part(pid), n = function (x, d) { return x != null ? x : d; };
      return n(p.estCap, c.cap.est) + n(p.estReg, c.reg.est) + n(p.estPost, c.post.est) + p.est;
    };

    // ---- 맨 위 머리 칸 (로봇팔 이상이 가장 먼저)
    if (!L) {
      v.hd = finishHd({ tone: 'amber', icon: ic.clock, title: '실데이터 불러오는 중', desc: '장비 서버에서 상태를 가져오고 있어요.', timeLabel: '', time: '', left: '', right: '' });
    } else if (s.robot !== 'ready' && robotManual()) {
      v.hd = finishHd(Object.assign({}, v.hd, { tone: 'amber', icon: ICON.hand, title: '로봇팔 수동 조작 중',
        desc: '로봇 드라이버를 꺼 두었어요. 작업하려면 장비 상태 화면 로봇팔 카드에서 «자동 조작»으로 바꿔 주세요.', right: '' }));
    } else if (s.robot !== 'ready') {
      v.hd = finishHd(Object.assign({}, v.hd, { tone: 'red', icon: ic.alert,
        title: f ? '로봇팔 ' + (f.level === 'estop' ? '비상정지' : f.text) : '로봇팔 상태를 알 수 없어요',
        desc: (f && f.hint ? f.hint : f && f.level === 'estop' ? '비상정지 버튼을 해제하면 자동으로 복구해요. 안 되면 [로봇 상태 다시 확인]을 눌러 주세요.' : '[로봇 상태 다시 확인]을 누르거나 장비 상태에서 드라이버를 다시 시작해 주세요.') + (JOB && s.phase !== 'idle' && (Q ? Q.msg : A && A.msg) ? ' · 작업: ' + (Q ? Q.msg : A.msg) : ''),
        right: '' }));
    } else if (s.phase === 'running') {
      var pr = A && A.now && A.now.progress;
      v.hd.title = v.hd.title.replace(/ \(\d+\/\d+\)/, '');
      if (n > 1) v.hd.title += ' · 부품 ' + (qi + 1) + '/' + n;
      if (s.step === 3 && pr && pr.label_count) v.hd.title += ' · 경로 ' + pr.label_index + '/' + pr.label_count;
      if (!A && Q) v.hd.title = (qi > 0 ? '다음 부품 준비 중 · ' : '작업 시작하는 중 · ') + partName(PID[Q.parts[qi]]) + (n > 1 ? ' · 부품 ' + (qi + 1) + '/' + n : '');
      if ((Q && Q.stopping) || (A && A.stopping)) v.hd.title = '정지하는 중 · ' + v.hd.title;
      if (Q) {
        var rem = comp.remain(s);
        for (var k = qi + 1; k < n; k++) rem += fullEst(PID[Q.parts[k]]);
        var all = s.cyc + rem;
        v.hd.time = mmss(rem);
        v.hd.left = '전체 ' + Math.round(100 * s.cyc / Math.max(1, all)) + '% · 경과 ' + mmss(s.cyc);
        v.hd.right = '완료 예정 ' + hms(Date.now() + rem * 1000);
      }
    } else if (s.phase === 'failed') {
      var fm = (Q ? Q.msg : A && A.msg) || '정합에 실패했어요.';
      v.hd.desc = fm + ' — 부품이 제자리에 있는지 확인한 뒤 [다시 정합]을 누르거나 [작업 취소]를 눌러 주세요. 그 전까지 로봇팔은 움직이지 않아요.';
    } else if (US) {
      v.hd = finishHd({ tone: homeFail ? 'red' : homing ? 'blue' : 'amber', icon: homing ? ic.clock : ic.alert,
        title: homing ? '홈 복귀 중 · 로봇이 홈 자세로 가고 있어요' : homeFail ? '홈 복귀 실패' : '작업 정지됨 · ' + (STEP_NAMES[s.step] || '') + ' 단계 · ' + partName(s.run[0]),
        desc: homing ? '끝나면 작업 처음 화면으로 돌아가요. 급하면 비상정지 버튼을 눌러 주세요.'
          : homeFail ? (HM.status || '홈 복귀를 마치지 못했어요') + ' — 로봇 상태를 확인한 뒤 [홈 복귀 다시]를 누르거나 [처음 화면으로]를 눌러 주세요.'
          : '[홈 복귀]를 누르면 로봇이 홈 자세로 돌아간 뒤 작업 처음 화면으로 가요.' + (f && f.at_home ? ' 로봇은 이미 홈 자세예요 — [처음 화면으로]만 눌러도 돼요.' : '') +
            (homeBlk ? ' 지금은 홈 복귀를 할 수 없어요: ' + homeBlk : ''),
        timeLabel: '', time: '', left: '', right: '' });
    } else if (s.phase === 'stopped' && JOB) {
      var nm = STEP_NAMES[s.step] || '';
      var st0 = Q ? Q.state : A && A.state;
      var msg = (Q ? Q.msg : A && A.msg) || '';
      v.hd.title = (st0 === 'failed' ? nm + ' 실패' : st0 === 'paused' ? '확인 필요 · ' + nm + ' 단계' : '작업 중단됨 · ' + nm + ' 단계') + ' · ' + partName(s.run[0]) + (n > 1 ? ' (' + (qi + 1) + '/' + n + ')' : '');
      v.hd.desc = RS && RS.paused ? '확인할 것 — ' + warnText(msg) + '. 이 오차로 괜찮으면 [강제 진행], 촬영부터 다시 하려면 [다시 시작]을 눌러 주세요.'
        : (msg ? msg + ' · ' : '') + (RS ? '[이어 하기]로 ' + RS.from + '부터 계속하거나, 부품을 다시 고르면 새 작업으로 시작해요.' : '부품을 다시 고르면 새 작업으로 시작해요.');
      if (st0 === 'paused') v.hd = finishHd(Object.assign(v.hd, { tone: 'amber' }));
    } else if (s.phase === 'done' && JOB) {
      var A2 = Q ? null : A;
      v.hd.desc = (A2 && A2.p95 != null ? '경로 오차 p95 ' + A2.p95.toFixed(2) + ' mm · 최대 ' + f1(A2.max) + ' mm. ' : '') + '완성된 제품을 꺼내고 [처음 화면으로]를 누른 뒤, 다음 제품을 올리고 부품을 골라 주세요.';
      v.hd.left = (Q ? Q.parts.map(function (p) { return 'path' + p; }).join(' → ') : 'path' + A2.part + ' ' + partName(A2.part_id)) + ' · 총 ' + fmtS(s.cyc);
    } else if (cam && cam.state === 'off') {
      v.hd = finishHd({ tone: 'red', icon: ic.alert, title: '카메라 드라이버 꺼짐', desc: '장비 상태 화면에서 [카메라 드라이버 다시 시작]을 눌러 주세요.', timeLabel: '', time: '', left: '', right: '' });
    } else if (s.cam !== 'ready') {
      v.hd.left = cam ? cam.label + (cam.detail ? ' · ' + cam.detail : '') : '';
    } else if (LJ && (LJ.busy || (LJ.others && LJ.others.length))) {
      v.hd = finishHd({ tone: 'blue', icon: ic.clock, title: '다른 로봇 작업 중', desc: (LJ.busy ? LJ.busy.name : LJ.others.join(' · ')) + ' · 끝나면 시작할 수 있어요.', timeLabel: '', time: '', left: '', right: nzTxt });
    } else if (block && s.sched.length) {
      v.hd = finishHd(Object.assign({}, v.hd, { tone: 'amber', icon: ic.alert, title: '지금은 시작할 수 없어요', desc: block }));
    }

    // ---- 아래 버튼: 시작 · 정지 · 다시 정합/취소 · 로봇 상태 다시 확인 (dc 파일 그대로) + 막힐 때 · 이어 하기
    if (v.act && v.act.showStart) {
      // 작업 시작 아래 둘째 버튼: dc 의 «이번 작업 리포트» 는 뺌 (2026-11-05 사용자 — 리포트는 맨 위 [작업 리포트]에서). 같은 날 넣은 정합 모드 고르기 버튼도
      // 사용자 «작업 시작 밑 모드 설정 버튼은 없어도 될 것 같아» 로 뺌 — 정합 모드는 [작업 설정]에서 고른다.
      // 정지·확인 대기 화면에서는 아래 분기가 둘째 버튼([처음 화면으로] 등)을 다시 켠다.
      v.act = Object.assign({}, v.act, { showRep: false });
      if (US) {
        var hOff = homing || !!homeBlk;
        v.act = Object.assign({}, v.act, { disabled: hOff, label: homing ? '홈 복귀 중…' : homeFail ? '홈 복귀 다시' : '홈 복귀', icon: ic.robot, iconFill: 'none',
          bg: hOff ? '#E4E8ED' : '#1F5FD6', fg: hOff ? '#6B7585' : '#FFFFFF', shadow: hOff ? 'none' : '0 14px 30px -14px rgba(31, 95, 214, 0.75)',
          cursor: hOff ? 'not-allowed' : 'pointer', primary: function () { comp.homeAfterStop(); },
          showRep: !homing, repLabel: '처음 화면으로' });               // 둘째 버튼은 dc 의 «중단된 작업 리포트» 자리
        v.openRepLast = function () {
          if (!(f && f.at_home) && !window.confirm('홈 복귀 없이 작업 처음 화면으로 갈까요?\n\n로봇은 지금 자리에 그대로 있어요. 다음 작업 전에 장비 상태 화면의 [홈 복귀]로 보낼 수 있어요.')) return;
          comp.cancel();
        };
      } else if (RS && RS.paused && s.phase === 'stopped') {
        // 확인 필요(최대 이동 2 mm 넘음 등)로 멈춤: [강제 진행] = 그 오차를 받아들이고 승인부터 · [다시 시작] = 지금 부품을 촬영부터 새로.
        // 둘째 버튼은 dc 의 «중단된 작업 리포트» 자리를 빌린다 (리포트는 맨 위 [작업 리포트]에서 그대로 받을 수 있음)
        v.act = Object.assign({}, v.act, { disabled: !!block, label: '강제 진행', icon: ic.play, iconFill: 'currentColor',
          bg: '#1F5FD6', fg: '#FFFFFF', shadow: '0 14px 30px -14px rgba(31, 95, 214, 0.75)', cursor: 'pointer', primary: function () { comp.resumeJob(); },
          showRep: true, repLabel: '다시 시작 · 촬영부터', __restart: true });
        v.openRepLast = function () { comp.restartJob(); };
      } else if (RS && s.phase === 'stopped') {
        v.act = Object.assign({}, v.act, { disabled: !!block, label: '이어 하기 · ' + RS.from + '부터', icon: ic.refresh, iconFill: 'none',
          bg: '#1F5FD6', fg: '#FFFFFF', shadow: '0 14px 30px -14px rgba(31, 95, 214, 0.75)', cursor: 'pointer', primary: function () { comp.resumeJob(); } });
      } else if (s.phase === 'done' && JOB) {
        // 작업 완료: dc 의 [다음 작업 시작](방금 고른 부품으로 바로 또 시작 — 이미 본딩한 제품에 다시 돌 수 있다)은 쓰지 않는다 (2026-11-05 사용자).
        // [처음 화면으로] → 완성품을 꺼내고 새 제품을 올린 뒤 부품을 골라 [작업 시작]
        v.act = Object.assign({}, v.act, { disabled: false, label: '처음 화면으로', icon: ic.check, iconFill: 'none',
          bg: '#1F5FD6', fg: '#FFFFFF', shadow: '0 14px 30px -14px rgba(31, 95, 214, 0.75)', cursor: 'pointer', primary: function () { comp.toIdle(); } });
      } else if (block && !v.act.disabled) {
        v.act = Object.assign({}, v.act, { disabled: true, bg: '#E4E8ED', fg: '#6B7585', shadow: 'none', cursor: 'not-allowed' });
      }
    }

    // ---- 카메라 카드
    if (cam && cam.state === 'off') {
      v.cam = Object.assign({}, v.cam, { sub: '카메라 드라이버 꺼짐 · 장비 상태에서 다시 시작', chip: '꺼짐', chipBg: '#FDECEA', chipFg: '#B42318', warming: false });
    } else if (cam && s.cam === 'ready') {
      var busyCam = cam.state === 'busy' || (s.phase === 'running' && s.step === 0);
      v.cam.sub = (cam.model || '3D 카메라') + ' · ' + (cam.label || '대기');
      v.cam.chip = busyCam ? '촬영 중' : '활성';
      v.cam.chipBg = busyCam ? '#EAF1FE' : '#E5F4EC';
      v.cam.chipFg = busyCam ? '#1748A8' : '#0A6A4A';
    }

    // ---- 로봇팔 카드
    if (f && s.robot !== 'ready' && robotManual()) {
      v.rb = Object.assign({}, v.rb, { sub: '드라이버를 꺼 둠 · 티치 펜던트 · FR5 화면으로 움직여요', chip: '수동 조작',
        border: '1.5px dashed #E0B66C', iconBg: '#FFF1DB', iconFg: '#8A4B00', chipBg: '#FFF1DB', chipFg: '#8A4B00' });
    } else if (f && s.robot !== 'ready') {
      v.rb = Object.assign({}, v.rb, { sub: f.text + (f.hint ? ' · ' + f.hint : ''), chip: fr5Chip(f)[1] });
    } else if (f && !(s.phase === 'running' && s.step === 3) && s.phase !== 'failed') {
      v.rb.sub = f.moving ? '움직이는 중' : f.at_home ? '원점에서 대기 중' : '대기 중 · 원점이 아니에요';
      if (f.moving || (LJ && (LJ.busy || (LJ.others && LJ.others.length)))) { v.rb.chip = '동작 중'; v.rb.chipBg = '#EAF1FE'; v.rb.chipFg = '#1748A8'; }
    }

    // ---- PC 카드
    var pc = L && L.pc;
    if (pc) {
      var dk = (pc.disks || [])[0];
      v.pcv = { cpu: pc.cpu != null ? Math.round(pc.cpu) + '%' : '—', mem: pc.mem_pct != null ? Math.round(pc.mem_pct) + '%' : '—', disk: dk && dk.pct != null ? Math.round(dk.pct) + '%' : '—' };
    }

    // ---- 노즐 · 압력 카드: 실제 토출 신호, 바꾸면 작업 설정에 저장 (다음 작업부터)
    if (f && f.dispense) v.nz = Object.assign({}, v.nz, { chip: '토출 중', chipBg: '#EAF1FE', chipFg: '#1748A8' });
    if (ST.dispense === false) v.nz = Object.assign({}, v.nz, { chip: '토출 끔 (설정)', chipBg: '#FFF1DB', chipFg: '#8A4B00' });
    if (s.nozzle && !s.nozzle.id) v.nz.sub = s.nozzle.g + ' · ' + s.pressure + ' kPa';
    if (v.nzRec) {
      var nres = { ok: 0, fail: 0, stop: 0 };
      s.nzRecs.forEach(function (r) { if (r.res in nres) nres[r.res]++; });
      var nset = s.nzRecs.filter(function (r) { return r.kind !== 'job'; }).length;
      v.nzRec.note = (nset ? '설정 변경 ' + nset + '건 · ' : '') + '오늘 실행 ' + (s.nzRecs.length - nset) + '건 · 성공 ' + nres.ok + (nres.fail ? ' · 실패 ' + nres.fail : '') + (nres.stop ? ' · 중단 ' + nres.stop : '');
    }
    if (v.nzd) v.nzd.desc = '다음 작업부터 적용돼요. 실제 압력은 디스펜서 앞면 손잡이로 맞춰 주세요.';

    // ---- 단계 4칸: 늘 «걸린 시간 / 예상 시간» (2026-11-06 사용자 — «늦음» · «완료» 꼬리 없이, 끝난 단계는 초록 글자로만).
    //      예상 시간은 fillSteps 가 예상보다 늦어지면 지금 걸린 시간을 평균에 넣어 늘린 값. 건너뛴 단계는 «건너뜀», 멈춘 단계는 «· 중단»
    var pt = s.run.length ? comp.part(s.run[0]) : null;
    var est = [c.cap.est, c.reg.est, c.post.est, pt ? pt.est : 0];
    (v.seg || []).forEach(function (g, i) {
      var gs = A && A.groups && A.groups[i];
      if (gs && gs.status === 'skip') { g.time = '건너뜀'; g.timeFg = '#5B6573'; return; }
      var stt = gs && gs.status;
      if (stt === 'done' || stt === 'run' || stt === 'stop') {
        g.time = fmtS(s.el[i] || 0) + ' / ' + fmtS(est[i]) + (stt === 'stop' ? ' · 중단' : '');
        if (stt === 'done') g.timeFg = '#0A6A4A';
      }
    });
    // ---- 작업 없이 부품만 골랐을 때의 예상: 실제로는 부품마다 [촬영 → 정합 → 검증 → 본딩]을 따로 하므로 단계마다 부품별 합 (2026-11-06 —
    //      dc 는 촬영 · 검증을 한 번만 세어 부품 5개면 14분 35초, 실제는 약 17분). 머리 칸 «예상 소요 시간» · 아래 «부품 n개 · 예상» 도 같은 합
    if (!JOB && s.sched && s.sched.length) {
      var sums = [0, 0, 0, 0];
      s.sched.forEach(function (id) {
        var p = comp.part(id), nn = function (x, d) { return x != null ? x : d; };
        sums[0] += nn(p.estCap, c.cap.est); sums[1] += nn(p.estReg, c.reg.est); sums[2] += nn(p.estPost, c.post.est); sums[3] += p.est;
      });
      var tot = sums[0] + sums[1] + sums[2] + sums[3];
      (v.seg || []).forEach(function (g, i) {
        if (/^예상 /.test(g.time || '')) { g.time = sums[i] > 0 ? '예상 ' + fmtS(sums[i]) : '—'; g.grow = Math.max(1, sums[i]).toFixed(2); }
      });
      if (v.hd && v.hd.timeLabel === '예상 소요 시간') v.hd.time = mmss(tot);
      if (v.hd && /예상 /.test(v.hd.left || '')) v.hd.left = v.hd.left.replace(/예상 .*$/, '예상 ' + fmtS(tot));
    }

    // ---- 본딩 순서 블록: 작업 중이면 부품마다 실제 상태와 걸린 시간
    if (JOB && v.blocks) {
      var SL = {
        wait: ['대기', '#4A5565', '#FFFFFF', '1.5px solid #D5DBE3', '#1F5FD6', '#C9D1DB'],
        run: ['진행 중', '#1748A8', '#F3F7FF', '1.5px solid #1F5FD6', '#1F5FD6', '#1F5FD6'],
        done: ['완료', '#0A6A4A', '#FFFFFF', '1.5px solid #CFE8DA', '#0B7A55', '#0B7A55'],
        stop: ['중단됨', '#B42318', '#FFFFFF', '1.5px solid #E3A8A3', '#D92D20', '#D92D20'],
      };
      v.blocks = v.blocks.map(function (b, k) {
        var rec = Q ? Q.autos[k] : null;
        var stt = Q ? (rec.state === 'done' ? 'done' : k === qi ? (s.phase === 'running' ? 'run' : s.phase === 'done' ? 'done' : 'stop') : 'wait') : (s.phase === 'done' ? 'done' : s.phase === 'running' ? 'run' : 'stop');
        var t = SL[stt];
        var dur = rec && rec.started ? ((rec.ended ? toClient(rec.ended) : Date.now()) - toClient(rec.started)) / 1000 : s.cyc;
        var pid = s.sched[k];
        var frac = stt === 'done' ? 1 : stt === 'run' || stt === 'stop' ? easeProg(dur, fullEst(pid)) : 0;
        return Object.assign({}, b, { state: stt === 'run' ? '진행 중 · ' + (STEP_NAMES[s.step] || '') : stt === 'stop' && rec && rec.state === 'paused' ? '확인 필요' : t[0],
          stateFg: t[1], bg: t[2], border: t[3], numBg: t[4], numFg: '#FFFFFF', bar: t[5], pct: (frac * 100).toFixed(1) + '%',
          time: stt === 'wait' ? '예상 ' + fmtS(fullEst(pid)) : fmtS(dur) + ' / ' + fmtS(fullEst(pid)),     // 끝난 블록도 «걸린 / 예상»
          done: stt === 'done', notDone: stt !== 'done' });
      });
      v.schedNote = (Q ? Q.parts.map(function (p) { return 'path' + p; }).join(' → ') + ' · 부품 ' + n + '개' : 'path' + JOB.A.part + ' · 이 화면 밖에서 시작한 작업') +
        ' · 정합 ' + (Q ? modeName(Q.settings.algo) : modeOfRun(JOB.A.mode)) + (s.phase === 'done' || s.phase === 'stopped' ? ' · 부품을 누르면 새로 고를 수 있어요' : '');
    } else if (v.schedNote && s.sched.length) {
      var tot = s.sched.reduce(function (a, id) { return a + fullEst(id); }, 0);
      v.schedNote = s.sched.length + '개 · 1번부터 차례로 (부품마다 촬영 → 정합 → 검증 → 본딩) · 예상 ' + fmtS(tot) + (s.sched.length > 1 ? ' · 블록을 좌우로 끌어 순서를 바꿔요' : '');
    }
    if (s.phase === 'done' && JOB) v.stage = Object.assign({}, v.stage, { hint: '부품을 누르면 다음 작업을 준비해요' });
    if (US) v.stage = Object.assign({}, v.stage, { hint: homing ? '홈 복귀 중 · 끝나면 처음 화면으로 가요' : '[홈 복귀]를 누르면 홈으로 돌아간 뒤 처음 화면으로 가요' });
    else if (s.phase === 'stopped' && JOB) v.stage = Object.assign({}, v.stage, { hint: RS ? '[이어 하기]로 계속하거나 부품을 다시 골라 새로 시작해요' : '부품을 다시 골라 새로 시작해요' });

    // ---- 작업 설정 대화상자: 실제 작업 설정 (작업 중에는 잠김)
    if (v.setv && v.setv.rows && L && L.ctl && L.ctl.settings) {
      var locked = s.phase === 'running';
      v.setv.rows = setRowsLive(comp, locked);
      v.setv.lockCount = locked ? '작업 중 잠김' : '다음 작업부터';
    }

    // ---- 리포트: 압력이 없는 실행은 «—», [저장]은 사진·PCD·실행 기록을 묶은 ZIP (토출 기록 내려받기 + report.md)
    if (v.rep) {
      (v.rep.rows || []).forEach(function (r) { (r.cells || []).forEach(function (cl) { if (cl.t === '— kPa') cl.t = '—'; }); });
      if (v.rep.md) v.rep.md = v.rep.md.replace(/— kPa/g, '—');
      var d0 = new Date(s.now);
      d0.setHours(0, 0, 0, 0);
      var allj = (s.jobs || []).filter(function (j) { return j.parts.some(function (x) { return x.st !== 'skip'; }); });
      var sel = s.repRange === 'last' ? allj.slice(-1) : s.repRange === 'today' ? allj.filter(function (j) { return j.end >= d0.getTime(); }) : periodJobs(comp);   // 'all' = 고른 기간
      var rids = sel.map(function (j) { return j.rid; }).filter(Boolean);
      var nImg = sel.filter(function (j) { return j.img; }).length;
      var nPcd = sel.filter(function (j) { return j.pcd; }).length;
      var dd = new Date(s.now), Pd = repPeriod(s);
      v.rep.file = 'bonding-report_' + (s.repRange === 'all' ? Pd.from.replace(/-/g, '') + (Pd.from === Pd.to ? '' : '-' + Pd.to.replace(/-/g, ''))
        : dd.getFullYear() + pad2(dd.getMonth() + 1) + pad2(dd.getDate()) + '_' + s.repRange) + '.zip';
      v.rep.size = 'ZIP · report.md + 사진 ' + nImg + '장 + PCD ' + nPcd + '개 + 실행 기록 ' + rids.length + '개';
      v.rep.note = '[저장]하면 리포트(.md)와 실행마다 사진·PCD·승인·실행 기록을 ZIP 하나로 받아요';
      v.rep.save = function () { if (rids.length) exportZip(comp, rids); };
    }
    v.navDot = !L || !fresh() || s.robot !== 'ready' || s.phase === 'failed' ? '#D92D20' : s.cam !== 'ready' ? '#C77700' : '#12A36D';
    return v;
  }

  function toast(comp, text, ms) {
    comp.setState({ toast: { text: text, until: Date.now() + (ms || 3500) } });
  }

  // 리포트 ZIP: 크기를 먼저 묻고(확인 창) 링크로 받는다 (큰 ZIP 을 브라우저 메모리에 올리지 않게)
  function exportZip(comp, rids) {
    var q = 'ids=' + encodeURIComponent(rids.join(',')) + (comp.state.repStats ? '&stats=1' : '');   // stats=1: report.md 에 부품별 본딩 시간 표
    comp.setState({ repMsg: 'ZIP 크기를 확인하는 중…', repTone: '' });
    fetch('api/report?check=1&' + q, { cache: 'no-store' }).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (d) { if (!r.ok) throw new Error(d.error || ('응답 ' + r.status)); return d; });
    }).then(function (cz) {
      var here = /^(localhost|127\.|\[?::1)/.test(location.hostname);
      var sys = L && L.pc && L.pc.disks && L.pc.disks[0];
      var msg = '작업 리포트를 ZIP으로 저장할까요?\n\n실행 ' + cz.n + '개 · 사진 ' + cz.image2d + '장 · PCD ' + cz.scan + '개 · 약 ' + cz.mb + ' MB\n' +
        '(report.md · runs.csv · 실행마다 승인 CSV · label YAML · 결과 · 실행 로그 · 사진 · PCD)' +
        (here ? '\n\n이 PC에서 받으면 다운로드 폴더(시스템 디스크' + (sys ? ', ' + Math.round(sys.pct) + '% 사용 중' : '') + ')에 저장돼요. 큰 ZIP은 다른 PC에서 받는 게 좋아요.' : '');
      if (!window.confirm(msg)) { comp.setState({ repMsg: '', repTone: '' }); return; }
      var a = document.createElement('a');
      a.href = 'api/report?' + q;
      a.download = '';
      document.body.appendChild(a);
      a.click();
      a.remove();
      comp.setState({ repMsg: 'ZIP을 만드는 중이에요 (약 ' + cz.mb + ' MB) · 다 되면 다운로드 폴더에 저장돼요', repTone: 'ok' });
    }).catch(function (e) {
      comp.setState({ repMsg: 'ZIP을 만들 수 없어요 · ' + e.message, repTone: 'warn' });
    });
  }

  // ---- 작업 리포트 (시연·실데이터 모두, 2026-11-05 사용자 요청)
  //   표 칸 = [작업 | 날짜 | 시각 | 부품 | 노즐 | 압력 | 본딩 시간 | 구분(성공 · 중단 · 실패)] — 예전엔 본딩 시간 뒤에 «(중단)», 날짜는 여러 날일 때만 시각 앞에
  //   (구분은 본딩 시간 바로 옆 맨 끝 칸 — 2026-11-05 사용자)
  //   범위 = 마지막 작업 · 오늘 · 날짜(직접 고른 기간 — dc 의 'all' 자리, 고르는 칸은 범위 카드 아래에 덧붙인다)
  var REP_HEAD = [{ t: '작업', al: 'left' }, { t: '날짜', al: 'left' }, { t: '시각', al: 'left' }, { t: '부품', al: 'left' },
    { t: '노즐', al: 'left' }, { t: '압력', al: 'right' }, { t: '본딩 시간', al: 'right' }, { t: '구분', al: 'center' }];
  var REP_KIND = { ok: ['성공', '#0A6A4A', 'transparent'], stop: ['중단', '#8A4B00', '#FFF9EE'], fail: ['실패', '#B42318', '#FFF4F3'] };
  function repInstall(P) {
    var origRM = P.repModel, origRV = P.repVals, origDU = P.componentDidUpdate, origMD = P.repMarkdown;
    if (typeof origRM !== 'function' || typeof origRV !== 'function') return;
    // [본딩 시간 통계]를 켜면 Markdown 원문(복사 · 시연 .md 저장) 맨 아래에 부품별 표를 더한다
    if (typeof origMD === 'function') P.repMarkdown = function (R) {
      var md = origMD.apply(this, arguments);
      if (!this.state.repStats || !R || !R.stats || !R.stats.length) return md;
      var self = this, d = function (x) { return x == null ? '—' : self.repDur(x); };
      return md + ['', '## 부품별 본딩 시간 (성공한 본딩 기준)', '', '| 부품 | 성공 / 전체 | 평균 | 최소 | 최대 |', '| --- | ---: | ---: | ---: | ---: |']
        .concat(R.stats.map(function (t) { return '| ' + [t.part, t.ok + ' / ' + t.n, d(t.avg), d(t.min), d(t.max)].join(' | ') + ' |'; })).join('\n') + '\n';
    };
    P.repModel = function () {
      var s = this.state, period = s.repRange === 'all';
      var full = origRM.apply(this, arguments), R = full, used = s.jobs || [];
      if (period) {                                        // dc 의 'all' 계산을 고른 기간의 작업으로 다시 (요약 · 합계 · Markdown 그대로)
        used = periodJobs(this);
        var s0 = this.state;
        this.state = Object.assign({}, s0, { jobs: used });
        try { R = origRM.apply(this, arguments); } finally { this.state = s0; }
        var Pd = repPeriod(s);
        R.title = '본딩 리포트 · ' + (Pd.from === Pd.to ? Pd.from : Pd.from + ' ~ ' + Pd.to);
        R.file = 'bonding-report_' + Pd.from.replace(/-/g, '') + (Pd.from === Pd.to ? '' : '-' + Pd.to.replace(/-/g, '')) + '.md';
        R.counts = full.counts;
      }
      // 줄마다 시작 시각 — dc repModel 과 같은 고르기·순서로 다시 센다 (dc 는 글자만 돌려줌)
      var d0 = new Date(s.now);
      d0.setHours(0, 0, 0, 0);
      var all = used.filter(function (j) { return j.parts.some(function (x) { return x.st !== 'skip'; }); });
      var sel = period ? all : s.repRange === 'last' ? all.slice(-1) : all.filter(function (j) { return j.end >= d0.getTime(); });
      var ts = [], kinds = [], by = {};
      sel.forEach(function (j) {
        var t = j.bondAt || j.ts;
        j.parts.forEach(function (x) {
          if (x.st === 'skip') return;
          var k = x.st !== 'stop' ? 'ok' : j.res === 'fail' ? 'fail' : 'stop';      // 실데이터 runJob 의 res, 시연은 done / stop
          ts.push(t);
          kinds.push(k);
          var b = by[x.id] || (by[x.id] = { n: 0, ok: [] });
          b.n += 1;
          if (k === 'ok' && x.dur > 0) b.ok.push(x.dur);
          t += x.dur * 1000;
        });
      });
      if (ts.length !== R.rows.length || (R.rows[0] && R.rows[0].length !== 6)) return R;      // dc 가 바뀌었으면 그대로
      var self = this;
      // 본딩 시간 통계 (부품별 — 성공한 본딩만 평균 · 최소 · 최대, 중단·실패는 횟수에만)
      R.stats = ['frame', 'speakerL', 'speakerR', 'templeL', 'templeR'].filter(function (id) { return by[id]; }).map(function (id) {
        var a = by[id].ok, sum = a.reduce(function (x, y) { return x + y; }, 0);
        return { part: self.part(id).name, n: by[id].n, ok: a.length, avg: a.length ? sum / a.length : null,
          min: a.length ? Math.min.apply(null, a) : null, max: a.length ? Math.max.apply(null, a) : null };
      });
      this.__repR = R;
      R.head = REP_HEAD;
      R.kinds = kinds;
      R.rows = R.rows.map(function (r, i) {
        return [r[0], self.repYmd(ts[i]), self.repHms(ts[i]), r[2], String(r[3]).replace(/ \(0\.00 mm\)$/, ''),   // 노즐 기록이 없던 예전 실행은 «— (0.00 mm)» → «—»
          r[4], String(r[5]).replace(/ \(중단\)$/, ''), REP_KIND[kinds[i]][0]];
      });
      var nk = function (k) { return kinds.filter(function (x) { return x === k; }).length; };
      // 요약 = 작업 수 · 성공 · 중단 · 실패 (마지막 작업 · 오늘 · 날짜 모두 — «본딩 시간 합계»는 2026-11-05 사용자 요청으로 뺌)
      R.summary = ['작업 ' + sel.length + '건', '성공 ' + nk('ok')].concat(nk('stop') ? ['중단 ' + nk('stop')] : []).concat(nk('fail') ? ['실패 ' + nk('fail')] : []).join(' · ');
      return R;
    };
    P.repVals = function () {
      var s = this.state, period = s.repRange === 'all';
      if (s.repOpen && period && isLive()) loadPeriodRuns(this);       // 30초마다 새로 (받으면 다시 그린다)
      var v = origRV.apply(this, arguments);
      var Pd = repPeriod(s), yr = String(new Date(s.now || Date.now()).getFullYear());
      var short = function (d) { return d.slice(0, 4) === yr ? d.slice(5) : d; };
      if (v.ranges && v.ranges[2]) Object.assign(v.ranges[2], { t: '날짜', sub: Pd.from === Pd.to ? short(Pd.from) : short(Pd.from) + ' ~ ' + short(Pd.to) });
      if (period) {
        v.emptyText = '고른 기간에 끝난 작업이 없어요. 아래에서 날짜를 바꿔 보세요.';
        if (isLive() && !PERIOD.jobs) v.summary = PERIOD.err ? '기록을 불러오지 못했어요 · ' + PERIOD.err : '기록을 불러오는 중…';
      }
      if (v.head && v.head.length === 8 && v.head[7].t === '구분') {
        var mono = "'IBM Plex Mono', ui-monospace, monospace";
        var tone = {};
        Object.keys(REP_KIND).forEach(function (k) { tone[REP_KIND[k][0]] = REP_KIND[k]; });
        v.cols = '52px 104px 84px minmax(110px, 1fr) minmax(110px, 1fr) minmax(70px, 0.7fr) minmax(92px, 0.8fr) 64px';
        v.minW = '720px';
        (v.rows || []).forEach(function (row) {
          var t = tone[row.cells[7] && row.cells[7].t] || REP_KIND.ok;
          row.bg = t[2];
          row.cells.forEach(function (c, k) {
            c.ff = k === 1 || k === 2 ? mono : 'inherit';
            c.fw = k === 3 || k === 6 || k === 7 ? 600 : 400;
            c.fg = k === 7 ? t[1] : k === 0 || k === 1 ? '#4A5565' : '#121722';
          });
        });
      }
      return v;
    };
    P.componentDidUpdate = function () {
      if (typeof origDU === 'function') origDU.apply(this, arguments);
      try { repDateSlot(this); } catch (e) { if (window.console) console.error('live.js 리포트 날짜', e); }
    };
  }
  // «날짜»를 고르면 범위 카드 아래에 [시작] ~ [끝] 날짜 칸 + 빠른 기간 (dc 칸 맨 끝에 덧붙여 Preact 가 dc 노드 순서를 건드리지 않게)
  function repDateSlot(comp) {
    var Pr = window.preact;
    var grp = document.querySelector('#app [aria-labelledby="mn-rep-title"] [role="group"][aria-label="리포트 범위"]');
    if (!Pr || !grp) return;
    var box = grp.parentNode;
    var slot = box.querySelector(':scope > .live-rep-dates');
    if (!slot) { slot = document.createElement('div'); slot.className = 'live-rep-dates'; box.appendChild(slot); }
    var s = comp.state, h = Pr.h;
    repStatsTable(comp);
    if (s.repRange !== 'all') { Pr.render(h('div', null, [repStatsSwitch(comp, h)]), slot); return; }
    var Pd = repPeriod(s), today = ymdOf(s.now || Date.now());
    var set = function (from, to) { comp.setState({ repDayFrom: from, repDayTo: to, repMsg: '' }); };
    var field = function (label, val, min, max, pick) {
      return h('label', { style: 'display:inline-flex;align-items:center;gap:8px;font-size:14px;font-weight:600;color:#4A5565;' }, [label,
        h('input', { type: 'date', value: val, min: min || null, max: max || null, onChange: function (e) { if (e.target.value) pick(e.target.value); },
          style: 'height:44px;padding:0 10px;border-radius:12px;border:1.5px solid #C3CCD7;background:#FFFFFF;color:#121722;font-size:16px;font-family:inherit;font-variant-numeric:tabular-nums;' })]);
    };
    var chip = function (t, from) {
      var on = Pd.from === from && Pd.to === today;
      return h('button', { type: 'button', onClick: function () { set(from, today); },
        style: 'height:36px;padding:0 12px;border-radius:999px;font-family:inherit;font-size:13px;font-weight:600;cursor:pointer;border:' + (on ? '2px solid #1F5FD6' : '1px solid #D5DBE3') +
          ';background:' + (on ? '#F3F7FF' : '#FFFFFF') + ';color:' + (on ? '#1748A8' : '#4A5565') + ';' }, t);
    };
    var d = new Date(s.now || Date.now());
    Pr.render(h('div', { style: 'display:flex;flex-direction:column;gap:8px;' }, [h('div', { style: 'display:flex;flex-wrap:wrap;align-items:center;gap:10px 12px;padding:12px 14px;border-radius:14px;background:#F5F7FA;border:1px solid #E2E7EE;' }, [
      field('시작', Pd.from, '', Pd.to, function (x) { set(x, Pd.to); }),
      h('span', { 'aria-hidden': 'true', style: 'color:#5B6573;font-weight:600;' }, '~'),
      field('끝', Pd.to, Pd.from, today, function (x) { set(Pd.from, x); }),
      h('div', { style: 'display:flex;flex-wrap:wrap;gap:6px;margin-left:auto;' }, [
        chip('최근 7일', ymdOf(dayMs(today) - 6 * 86400000)),
        chip('최근 30일', ymdOf(dayMs(today) - 29 * 86400000)),
        chip('이번 달', d.getFullYear() + '-' + pad2(d.getMonth() + 1) + '-01'),
      ]),
    ]), repStatsSwitch(comp, h)]), slot);
  }
  // [본딩 시간 통계] 켜기/끄기 — 켜면 리포트 표 아래에 부품별 평균 표, Markdown 원문 · 저장 ZIP 의 report.md 맨 아래에도 같은 표 (2026-11-05 사용자)
  function repStatsSwitch(comp, h) {
    var on = !!comp.state.repStats;
    return h('button', { type: 'button', role: 'switch', 'aria-checked': on, onClick: function () { comp.setState({ repStats: !on }); },
      style: 'display:flex;align-items:center;gap:12px;width:100%;padding:10px 14px;border-radius:14px;font-family:inherit;text-align:left;cursor:pointer;' +
        'border:' + (on ? '1.5px solid #1F5FD6' : '1px solid #D5DBE3') + ';background:' + (on ? '#F3F7FF' : '#FFFFFF') + ';' }, [
      h('span', { 'aria-hidden': 'true', style: 'position:relative;flex:none;width:40px;height:24px;border-radius:999px;transition:background .15s;background:' + (on ? '#1F5FD6' : '#C3CCD7') + ';' },
        h('span', { style: 'position:absolute;top:3px;left:' + (on ? '19px' : '3px') + ';width:18px;height:18px;border-radius:50%;background:#FFFFFF;box-shadow:0 1px 2px rgba(16,24,40,.25);transition:left .15s;' })),
      h('span', { style: 'display:flex;flex-direction:column;gap:2px;min-width:0;' }, [
        h('span', { style: 'font-size:15px;font-weight:700;color:' + (on ? '#1748A8' : '#121722') + ';' }, '본딩 시간 통계'),
        h('span', { style: 'font-size:13px;color:#5B6573;' }, on ? '켜짐 — 부품별 평균 본딩 시간 표를 리포트 아래에 더해요' : '켜면 부품별 평균 본딩 시간 표를 리포트 아래에 더해요')]),
    ]);
  }
  // 부품별 본딩 시간 표 — dc 의 미리보기 표(스크롤 칸) 바로 아래에 (Preact 가 그 사이에 끼운 노드를 옮기면 그릴 때마다 다시 제자리로)
  function repStatsTable(comp) {
    var Pr = window.preact, h = Pr.h, s = comp.state;
    var dlg = document.querySelector('#app [aria-labelledby="mn-rep-title"]');
    if (!dlg) return;
    var tbl = dlg.querySelector('[role="table"][aria-label="본딩 리포트"]');
    var box = tbl && tbl.parentNode;
    var slot = dlg.querySelector('.live-rep-stats');
    var R = comp.__repR;
    var show = !!(box && s.repStats && R && R.stats && R.stats.length);
    if (!show) { if (slot) { Pr.render(null, slot); slot.style.display = 'none'; } return; }
    if (!slot) { slot = document.createElement('div'); slot.className = 'live-rep-stats'; }
    if (box.nextSibling !== slot) box.parentNode.insertBefore(slot, box.nextSibling);
    slot.style.display = '';
    var d = function (x) { return x == null ? '—' : comp.repDur(x); };
    var cols = 'minmax(120px, 1.4fr) repeat(4, minmax(76px, 1fr))';
    var cell = function (t, al, st) { return h('div', { role: 'cell', style: 'padding:8px;text-align:' + al + ';white-space:nowrap;' + (st || '') }, t); };
    Pr.render(h('div', { style: 'display:flex;flex-direction:column;gap:8px;' }, [
      h('div', { style: 'display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 10px;' }, [
        h('span', { style: 'font-size:16px;font-weight:700;color:#121722;' }, '부품별 본딩 시간'),
        h('span', { style: 'font-size:13px;color:#5B6573;' }, '평균 · 최소 · 최대는 성공한 본딩만 — 중단 · 실패는 횟수에만 세요')]),
      h('div', { role: 'table', 'aria-label': '부품별 본딩 시간', style: 'border-radius:14px;border:1px solid #E2E7EE;background:#FFFFFF;overflow:hidden;font-size:14px;font-variant-numeric:tabular-nums;' }, [
        h('div', { role: 'row', style: 'display:grid;grid-template-columns:' + cols + ';padding:0 8px;background:#F7F9FC;border-bottom:1px solid #E8ECF1;font-size:13px;font-weight:600;color:#5B6573;' },
          [cell('부품', 'left'), cell('성공 / 전체', 'right'), cell('평균', 'right'), cell('최소', 'right'), cell('최대', 'right')]),
      ].concat(R.stats.map(function (t, i) {
        return h('div', { role: 'row', style: 'display:grid;grid-template-columns:' + cols + ';padding:0 8px;' + (i < R.stats.length - 1 ? 'border-bottom:1px solid #F0F2F5;' : '') }, [
          cell(t.part, 'left', 'font-weight:600;color:#121722;'), cell(t.ok + ' / ' + t.n, 'right', 'color:#4A5565;'),
          cell(d(t.avg), 'right', 'font-weight:700;color:#121722;'), cell(d(t.min), 'right', 'color:#4A5565;'), cell(d(t.max), 'right', 'color:#4A5565;')]);
      }))),
    ]), slot);
  }

  function installMain(Comp) {
    var P = Comp.prototype;
    stpCfg(P);
    nzCfg(P);
    var orig = { scenario: P.scenario, tick: P.tick, renderVals: P.renderVals };
    P.scenario = function (name) {
      var s = orig.scenario.call(this, name);
      if (!isLive()) return s;
      return Object.assign(s, { sched: [] }, mainState(this));
    };
    P.tick = function () {
      if (!isLive()) return orig.tick.call(this);
      var now = Date.now();
      var s = this.state;
      var p = {};
      if (s.toast && now > s.toast.until) p.toast = null;
      var running = s.phase === 'running';
      if (at !== this.__lvAt || (running && now - (this.__lvT || 0) >= 250) || now - s.now >= 1000 || 'toast' in p) {
        Object.assign(p, mainState(this), { now: now });
        if (s.askStop && p.phase !== 'running') p.askStop = false;
        this.__lvAt = at;
        this.__lvT = now;
        this.setState(p);
      }
    };
    P.renderVals = function () {
      var v = orig.renderVals.call(this);
      v = isLive() ? mainVals(this, v) : v;
      (v.blocks || []).forEach(function (b) { b.name = wrapUnderscore(b.name); });
      // [다시 시작]이 리포트 버튼 자리를 빌릴 때는 그 버튼의 문서 그림을 숨긴다 (dc 버튼의 그림은 고정이라)
      if (document.body) document.body.classList.toggle('live-restart-act', !!(v.act && v.act.__restart));
      // 다듬기 CSS 의 상태 (작업 중 = 머리 칸 그림이 숨 쉼, 완료 = 체크가 톡)
      if (document.body) { document.body.classList.toggle('live-running', this.state.phase === 'running'); document.body.classList.toggle('live-done', this.state.phase === 'done'); }
      // 작업 중 → 완료로 바뀌는 순간 한 번 알림 소리 (화면을 처음 열었을 때 이미 끝난 작업이면 울리지 않음)
      if (this.__phPrev === 'running' && this.state.phase === 'done') chimeDone();
      this.__phPrev = this.state.phase;
      return datedNzRecs(this, nzGaugeVals(this, cardSubs(v)));
    };
    repInstall(P);
    // 부품 고르기: 끝나거나 멈춘 작업 화면에서 부품을 건드리면 그 작업을 화면에서 내리고 새로 고른다
    var dismiss = function (comp) {
      var J = activeJob(comp);
      if (J && comp.state.phase !== 'running' && comp.state.phase !== 'failed') comp.__dismissed = J.Q ? J.Q.id : J.A.id;
    };
    ['pickPart', 'addAll', 'clearAll', 'moveBy', 'dragDown'].forEach(function (k) {
      var o = P[k];
      if (typeof o !== 'function') return;
      P[k] = function () {
        if (!isLive()) return o.apply(this, arguments);
        // 작업 완료 화면에서 새 부품을 누르면 끝난 부품은 빼고 새로 고른다 (예전엔 끝난 부품 + 새 부품 둘이 골라졌다 — 2026-11-06 사용자)
        if ((k === 'pickPart' || k === 'addAll') && this.state.phase === 'done' && activeJob(this)) {
          var self = this, args = arguments;
          dismiss(this);
          this.setState({ sched: [], run: [] }, function () { o.apply(self, args); });
          return;
        }
        dismiss(this);
        return o.apply(this, arguments);
      };
    });
    var say = function (comp, text, ms) { toast(comp, text, ms); };
    P.start = (function (o) {
      return function () {
        if (!isLive()) return o.apply(this, arguments);
        var self = this;
        var s = this.state;
        if (s.phase === 'running') return;
        var b = startBlock();
        if (b) return say(this, b, 6000);
        if (s.cam !== 'ready') return say(this, '카메라 예열이 끝나야 시작할 수 있어요', 5000);
        if (s.robot !== 'ready') return say(this, '로봇팔 상태를 먼저 확인해 주세요', 5000);
        var ids = (s.sched || []).slice();
        if (!ids.length) return say(this, '작업할 부품을 골라 주세요');
        var ST = (L.ctl && L.ctl.settings) || {};
        if (ST.dispense && (!ST.nozzle || !ST.pressure)) return say(this, '[노즐 · 압력]에서 노즐과 압력을 넣어 주세요', 6000);
        var parts = ids.map(function (id) { return PART_NO[id]; });
        var spk = ST.algo === 'c8' && parts.some(function (p) { return p === 2 || p === 3; });
        var txt = '작업을 시작할까요?\n\n' + parts.map(function (p, i) { return (i + 1) + '. path' + p + ' ' + partName(PID[p]); }).join('\n') +
          '\n\n정합 모드: ' + (ALGO_NAME[ST.algo] || ST.algo) + (spk ? ' (스피커는 Swift)' : '') + (ST.algo === 'none' ? '' : ' · 촬영 ' + ST.fuse + '장') +
          '\nTCP: ' + (ST.label_set === 'user' ? '내 설정 (label YAML 그대로)' : '노즐 TCP ' + Number(ST.tcp_z_mm).toFixed(1) + ' mm 통일') +
          '\n' + (ST.dispense ? '토출: ' + ST.nozzle + ' · ' + ST.pressure + ' kPa — 로봇이 움직이며 접착제를 토출해요' : '토출 없이 경로만 — 디스펜서는 켜지 않아요') +
          '\n\n부품마다 촬영 → 정합 → 승인 → 검증 → 로봇 실행을 차례로 해요. 최대 이동이 2 mm를 넘거나 확인이 필요하면 거기서 멈춰요.' + SAFETY;
        if (!window.confirm(txt)) return;
        say(this, '작업 시작을 요청하는 중…', 3000);
        post('job-start', { parts: parts }).then(function () { say(self, '작업을 시작했어요 · ' + parts.map(function (p) { return 'path' + p; }).join(' → '), 4000); })
          .catch(function (e) { say(self, '작업을 시작하지 못했어요 · ' + e.message, 9000); });
      };
    })(P.start);
    P.resumeJob = function () {
      var self = this;
      var RS = resumable(this);
      if (!RS) return;
      var b = startBlock();
      if (b) return say(this, b, 6000);
      var txt = RS.paused
        ? '강제 진행할까요?\n\npath' + RS.part + ' ' + partName(PID[RS.part]) + ' — ' + warnText(RS.msg) + '\n→ 이 오차를 받아들이고 지금 정합 결과로 승인 → 검증 → 로봇 실행까지 해요' +
          (resumeLeft(this) > 1 ? ', 남은 부품도 차례로 해요.' : '.') + SAFETY
        : 'path' + RS.part + ' ' + partName(PID[RS.part]) + ' — ' + RS.from + '부터 이어서 로봇 실행까지 하고, 남은 부품도 차례로 해요.' + SAFETY;
      if (!window.confirm(txt)) return;
      post('job-resume').then(function () { say(self, RS.paused ? '강제 진행하는 중이에요 · 승인부터' : '이어 하는 중이에요', 3000); })
        .catch(function (e) { say(self, (RS.paused ? '강제 진행하지 못했어요 · ' : '이어 하지 못했어요 · ') + e.message, 9000); });
    };
    // 다시 시작 (확인 필요에서): 지금 부품을 촬영부터 새로 — 지금 부품 + 남은 부품으로 새 작업 시작(job-start).
    // 멈춘 작업은 «돌고 있음»이 아니라서 ctl·엔진이 새 작업으로 바로 바꾼다 (한 번에 요청 — 실패하면 멈춘 작업은 그대로 남아 [강제 진행] 가능).
    // 끝난 앞 부품은 다시 하지 않는다.
    P.restartJob = function () {
      var self = this;
      var J = activeJob(this);
      var Q = J && J.Q;
      if (!Q || ['paused', 'failed', 'stopped'].indexOf(Q.state) < 0) return;
      var b = startBlock();
      if (b) return say(this, b, 6000);
      var parts = Q.parts.slice(Math.min(Q.idx, Q.parts.length - 1));
      var txt = '촬영부터 다시 할까요?\n\npath' + parts[0] + ' ' + partName(PID[parts[0]]) + ' — 지금 정합 결과는 쓰지 않고 새로 찍어서 정합 → 승인 → 검증 → 로봇 실행까지 해요' +
        (parts.length > 1 ? ', 남은 부품(' + parts.slice(1).map(function (p) { return 'path' + p; }).join(' → ') + ')도 차례로 해요.' : '.') +
        '\n부품이 지그에 제대로 놓였는지 먼저 확인해 주세요.' + SAFETY;
      if (!window.confirm(txt)) return;
      say(this, '촬영부터 다시 시작하는 중…', 3000);
      post('job-start', { parts: parts }).then(function () { say(self, '촬영부터 다시 시작했어요 · ' + parts.map(function (p) { return 'path' + p; }).join(' → '), 4000); })
        .catch(function (e) { say(self, '다시 시작하지 못했어요 · ' + e.message, 9000); });
    };
    P.confirmStop = (function (o) {
      return function () {
        if (!isLive()) return o.apply(this, arguments);
        var self = this;
        this.setState({ askStop: false });
        say(this, '정지를 보내는 중…', 3000);
        post('job-stop').then(function () { say(self, '정지를 보냈어요 · 멈추면 [홈 복귀] 버튼이 떠요', 5000); })
          .catch(function (e) { say(self, '정지를 보내지 못했어요 · 비상정지 버튼을 쓰세요 · ' + e.message, 10000); });
      };
    })(P.confirmStop);
    P.retry = (function (o) {
      return function () {
        if (!isLive()) return o.apply(this, arguments);
        if (!resumable(this)) return say(this, '이 화면 밖에서 시작한 작업은 이어 할 수 없어요 · 부품을 골라 새로 시작해 주세요', 7000);
        this.resumeJob();
      };
    })(P.retry);
    P.homeAfterStop = function () {                    // [정지] 뒤 [홈 복귀] — 성공하면 서버가 작업을 정리 → 처음 화면
      var self = this;
      if (!window.confirm('로봇을 홈(init_set 자세)으로 보낼까요?\n\n로봇이 움직여요 (MoveIt 계획 · 충돌 검사). 끝나면 작업 처음 화면으로 돌아가요.' + SAFETY)) return;
      say(this, '홈 복귀를 보내는 중…', 3000);
      post('fr5', { action: 'home', reset: true }).then(function () { say(self, '홈 복귀를 시작했어요 · 끝나면 처음 화면으로 가요', 5000); })
        .catch(function (e) { say(self, '홈 복귀를 시작하지 못했어요 · ' + e.message, 9000); });
    };
    // 작업 완료 화면의 [처음 화면으로]: 끝난 작업을 화면에서 내리고 고른 부품도 비운다 (장비에는 아무것도 보내지 않음 — 끝난 작업은 서버 기록 그대로)
    P.toIdle = function () {
      var J = activeJob(this);
      if (J) this.__dismissed = J.Q ? J.Q.id : J.A.id;
      this.setState({ phase: 'idle', sched: [], run: [], step: 0 });
    };
    P.cancel = (function (o) {
      return function () {
        if (!isLive()) return o.apply(this, arguments);
        var self = this;
        var J = activeJob(this);
        if (J) this.__dismissed = J.Q ? J.Q.id : J.A.id;
        if (J && J.Q) post('job-cancel').catch(function (e) { say(self, e.message, 6000); });
        this.setState({ phase: 'idle' });
      };
    })(P.cancel);
    P.recheck = (function (o) {
      return function () {
        if (!isLive()) return o.apply(this, arguments);
        var self = this;
        if (robotManual()) return say(self, MANUAL_MSG, 6000);       // 수동 조작 = 드라이버를 꺼 둠 → 복구할 것이 없다
        if (!window.confirm('로봇을 활성화(복구)할까요?\n\n오류 초기화 → 활성화 → 제어 다시 시작을 차례로 해요. 비상정지 버튼이 풀려 있어야 해요.')) return;
        post('fr5', { action: 'enable' }).then(function (r) { say(self, '복구 요청을 보냈어요 · ' + ((r && r.message) || ''), 6000); })
          .catch(function (e) { say(self, '복구하지 못했어요 · ' + e.message, 9000); });
      };
    })(P.recheck);
    P.nzSave = (function (o) {
      return function (e) {
        if (!isLive()) return o.apply(this, arguments);
        var self = this;
        if (!this.canNozzle() || !this.state.nzDraft) return;
        var dv = this.nzDraftVals();
        if (!dv.idOk || !dv.pOk) return;
        var noz = dv.g === '직접' ? 'ID ' + dv.id.toFixed(2) + 'mm' : dv.g;
        var memo = String((dv.d && dv.d.memo) || '').trim();
        this.setState({ nzOpen: false, nzDraft: null });
        saveSettings(this, { nozzle: noz, pressure: dv.p, _note: memo }).then(function () { say(self, '노즐 ' + noz + ' · ' + dv.p + ' kPa로 저장했어요 · 다음 작업부터 기록돼요', 4000); });
      };
    })(P.nzSave);
  }

  // ---------------------------------------------------------------- 장비 상태 (Status)
  function gauge(name, val, detail) {
    var C = 2 * Math.PI * 32;
    var v = val == null ? 0 : val;
    var tone = val == null ? 'ok' : v >= 90 ? 'bad' : v >= 75 ? 'warn' : 'ok';
    return {
      name: name, detail: detail, tone: tone,
      pct: val == null ? '—' : Math.round(v) + '%',
      color: tone === 'bad' ? '#D92D20' : tone === 'warn' ? '#C77700' : '#1F5FD6',
      dash: (C * Math.max(0.5, v) / 100).toFixed(1) + ' ' + C.toFixed(1),
      state: val == null ? '값 없음' : tone === 'bad' ? '위험 · 확인 필요' : tone === 'warn' ? '주의' : '여유 있음',
      stateFg: tone === 'bad' ? '#B42318' : tone === 'warn' ? '#8A4B00' : '#0A6A4A',
    };
  }

  function statusVals(comp, v) {
    var cards = v.cards || [];
    var camC = Object.assign({}, cards[0]);
    var rbC = Object.assign({}, cards[1]);
    var pcC = Object.assign({}, cards[2]);
    var base = { hasBar: false, barLabel: '', barText: '', barPct: '0%', barColor: '#C77700', barTrack: '#F3E6CF', barFg: '#8A4B00', hasNote: false, note: '', noteBg: '#F7F9FC', noteFg: '#4A5565' };
    var ctl = function (label) { return { label: label, btn: BTN_OFF, hasNote: true, note: 'PC 재부팅은 연결하지 않았어요 (관리자 권한이 필요해요).', ask: function () { comp.setState({ toast: { text: 'PC 재부팅은 이 화면에서 할 수 없어요', until: Date.now() + 3500 } }); } }; };
    // 카메라 · 로봇팔: 드라이버 다시 시작 (serve.py → ctl.py)
    var RS = (L && L.ctl && L.ctl.restart) || {};
    var rctl = function (dev, label, idle) {
      var r = RS[dev];
      var act = restartActive(dev);
      var block = act ? '' : restartBlock(dev);
      var recent = r && r.ended && Date.now() - toClient(r.ended) < 180000;
      var el = act ? Math.max(0, (Date.now() - toClient(r.started)) / 1000) : 0;
      var kn = rsKind(r);
      var man = dev === 'robot' && robotManual() && !act;          // 수동 조작 중 = 드라이버를 꺼 둠 → 다시 시작은 «자동 조작»으로
      return {
        label: act ? (r.kind === 'manual' ? '수동 조작으로 바꾸는 중' : r.kind === 'auto' ? '자동 조작으로 바꾸는 중' : '다시 시작 중') + ' · ' + Math.round(el) + '초' : label,
        btn: act || block || man ? BTN_OFF : BTN_SEC,
        hasNote: true,
        note: act ? r.msg : man ? '수동 조작 중이라 드라이버를 꺼 두었어요 · «자동 조작»으로 바꾸면 다시 떠요' + (recent && !r.ok ? ' · 마지막: ' + r.msg : '')
          : recent ? (r.ok ? kn + ' 완료 · ' + hms(toClient(r.ended)) + ' · ' + r.msg : kn + ' 실패 · ' + r.msg) : block || idle,
        ask: function () { comp.ask(dev); },
      };
    };
    var rbar = function (dev, expect) {
      var r = RS[dev];
      if (!restartActive(dev)) return {};
      var el = Math.max(0, (Date.now() - toClient(r.started)) / 1000);
      var fr = Math.min(0.95, el / expect);
      return { hasBar: true, barLabel: rsKind(r), barText: { stopping: '끄는 중', starting: '띄우는 중', waiting: '연결 기다리는 중' }[r.phase] + ' · ' + Math.round(el) + '초', barPct: (fr * 100).toFixed(1) + '%', barColor: '#1F5FD6', barTrack: '#E3ECFD', barFg: '#1748A8' };
    };
    var stale = !fresh();
    var cam = L && L.camera;
    var f = L && L.fr5;
    var pc = L && L.pc;
    var A = L && L.job && L.job.auto;
    var running = jobRunning();

    // 카메라
    var camTone = !cam ? 'warn' : cam.state === 'off' ? 'bad' : cam.state === 'warming' ? 'warn' : cam.state === 'busy' || cam.key === 'hold' ? 'run' : 'ok';
    var camChip = !cam ? '상태 모름' : cam.state === 'off' ? '드라이버 꺼짐' : cam.state === 'warming' ? '비활성 · 예열 중' : cam.state === 'busy' ? '촬영 중' : cam.key === 'hold' ? '로봇 동작 중' : '정상';
    var t = cam && cam.temp;
    Object.assign(camC, base, chip(camTone, camChip), {
      sub: cam && cam.model ? cam.model + (cam.serial ? ' · ' + cam.serial : '') : '3D 카메라',
      iconBg: camTone === 'ok' || camTone === 'run' ? '#EAF1FE' : '#E6E9EE', iconFg: camTone === 'ok' || camTone === 'run' ? '#1F5FD6' : '#7A8494',
      rows: !cam ? [row('상태', '값을 받는 중', 'info')] : [
        row('상태', cam.label + (cam.detail ? ' · ' + cam.detail : ''), camTone === 'run' ? 'run' : camTone),
        row('연결', cam.status === 'connected' ? '연결됨' + (cam.link ? ' · ' + String(cam.link).replace(/^link/, '').replace('Gbps', ' Gbps') : '') : cam.state === 'off' ? '드라이버 꺼짐' : String(cam.status || '모름'), cam.status === 'connected' ? 'ok' : 'bad'),
        row('온도', t ? 'Lens ' + f1(t.Lens) + ' · DMD ' + f1(t.DMD) + ' °C' + (cam.stable ? ' · 안정' : '') : 'overlay 드라이버가 아니라 온도를 못 읽어요', t ? (cam.stable === false ? 'warn' : 'ok') : 'info'),
        row('촬영 설정', cam.settings || '—', 'info'),
        row('마지막 촬영', cam.last_capture ? hms(toClient(cam.last_capture)) + ' · ' + ago(toClient(cam.last_capture)) : '—', 'info'),
      ],
      ctl: rctl('camera', '드라이버 다시 시작','카메라가 응답하지 않거나 촬영이 안 될 때 써요. 카메라 대기 launch를 끄고 다시 띄우며, 끝나면 예열을 다시 해요.'),
    });
    if (restartActive('camera')) Object.assign(camC, chip('run', '다시 시작 중'), rbar('camera', 40));
    if (cam && cam.state === 'warming') Object.assign(camC, { hasBar: true, barLabel: '예열 진행', barText: Math.floor(cam.warm * 100) + '% · 약 ' + dur(cam.warm_left) + ' 남음', barPct: (cam.warm * 100).toFixed(1) + '%', hasNote: true, note: '예열이 끝나기 전에는 촬영과 정합을 할 수 없어요. 끝나면 자동으로 활성화돼요.', noteBg: '#FFF7EA', noteFg: '#6B3B00' });
    if (cam && cam.state === 'off') Object.assign(camC, { hasNote: true, note: '카메라 드라이버가 꺼져 있어요. tmux aiglass 창 1(camera)에서 다시 띄워 주세요 (~/aiglass_ws/autostart.sh camera).', noteBg: '#FDECEA', noteFg: '#7A1A12' });

    // 로봇팔
    var fc = fr5Chip(f);
    var rbTone = running && A.step === 3 && f && f.level === 'ok' ? 'run' : fc[0];
    Object.assign(rbC, base, chip(rbTone, rbTone === 'run' ? '본딩 중' : fc[1]), {
      sub: 'FR5 본딩 로봇',
      iconBg: rbTone === 'bad' ? '#FDECEA' : '#EAF1FE', iconFg: rbTone === 'bad' ? '#B42318' : '#1F5FD6',
      rows: !f ? [row('상태', '값을 받는 중', 'info')] : [
        row('상태', rbTone === 'run' ? '본딩 중 · path' + A.part + ' ' + partName(A.part_id) : f.text, rbTone === 'run' ? 'run' : fc[0]),
        row('연결', f.reachable === false ? '제어박스 응답 없음' : f.drivers > 1 ? '드라이버 ' + f.drivers + '개 (하나만 있어야 해요)' : f.drivers === 0 ? '드라이버 꺼짐' : '연결됨', f.reachable === false || f.drivers !== 1 ? 'bad' : 'ok'),
        row('비상정지 버튼', f.estop_released === true ? '해제됨' : f.estop_released === false ? '눌림' : '모름', f.estop_released === true ? 'ok' : f.estop_released === false ? 'bad' : 'info'),
        row('활성화', f.enabled === true ? '켜짐' : f.enabled === false ? '꺼짐' : '모름', f.enabled === true ? 'ok' : f.enabled === false ? 'bad' : 'info'),
        row('현재 위치', f.moving ? '움직이는 중' : f.at_home ? '원점' : f.at_home === false ? '원점이 아니에요' : '—', f.moving ? 'run' : 'info'),
        row('디스펜서', f.interlock ? '인터록 · ' + (f.interlock_reason || '토출 막힘') : f.dispense ? '토출 중' : '꺼짐', f.interlock ? 'bad' : f.dispense ? 'run' : 'ok'),
      ],
      ctl: rctl('robot', '드라이버 다시 시작','로봇이 응답하지 않거나 오류가 풀리지 않을 때 써요. 로봇 launch(demo_gripper)만 다시 띄우고 제어박스 전원은 그대로예요.'),
    });
    if (restartActive('robot')) Object.assign(rbC, chip('run', RS.robot.kind === 'manual' ? '수동 조작으로' : RS.robot.kind === 'auto' ? '자동 조작으로' : '다시 시작 중'), rbar('robot', RS.robot.kind === 'manual' ? 15 : 60));
    else if (robotManual()) {
      Object.assign(rbC, chip('warn', '수동 조작'), { iconBg: '#FFF1DB', iconFg: '#8A4B00', hasNote: true, noteBg: '#FFF7EA', noteFg: '#6B3B00',
        note: '수동 조작 중이에요 · 로봇 드라이버를 꺼 두어 티치 펜던트 · FR5 화면으로 움직일 수 있어요. 작업 · 토출 테스트 · 홈 복귀는 «자동 조작»으로 바꾼 뒤에 돼요. 제어박스를 수동 모드로 바꿨다면 자동 모드로 돌려 놓아 주세요.' });
      if (f) {
        rbC.rows = rbC.rows.slice();
        rbC.rows[0] = row('상태', '수동 조작 · 드라이버 꺼 둠', 'warn');
        if (f.drivers === 0 && f.reachable !== false) rbC.rows[1] = row('연결', '드라이버 꺼 둠 (수동 조작)', 'warn');
      }
    }
    else if (f && f.level !== 'ok') Object.assign(rbC, { hasNote: true, note: f.hint || (f.level === 'estop' ? '비상정지 버튼을 돌려 해제하면 자동으로 복구해요.' : '로봇 드라이버(tmux aiglass 창 0)를 확인해 주세요.'), noteBg: '#FDECEA', noteFg: '#7A1A12' });

    // PC
    var disks = (pc && pc.disks) || [];
    var sys = disks[0];
    var ssd = disks[1];
    var gauges = !pc ? [] : [
      gauge('CPU', pc.cpu, pc.cores_n + '코어'),
      gauge('GPU', pc.gpu, '사용률'),
      gauge('메모리', pc.mem_pct, f1(pc.mem_used_gb) + ' / ' + f1(pc.mem_total_gb) + ' GB'),
      // 원 그래프 넷째 칸 = 기록 SSD, 시스템 디스크(eMMC)는 아래 줄로 (2026-11-06 사용자 «PC 창에 시스템 디스크보다 SSD 용량, 시스템 디스크는 밑에서»)
      Object.assign(gauge('기록 SSD', ssd && ssd.pct, ssd ? Math.round(ssd.used_gb) + ' / ' + Math.round(ssd.total_gb) + ' GB' : '안 붙어 있어요'),
        ssd ? {} : { state: '안 붙어 있어요', stateFg: '#8A4B00', tone: 'warn' }),
    ];
    var sysTone = !sys ? 'info' : sys.pct >= 90 ? 'bad' : sys.pct >= 75 ? 'warn' : 'ok';
    // 카드 칩 · 맨 위 요약은 아래 줄의 시스템 디스크도 같이 본다
    var pcItems = gauges.concat(sys ? [{ name: '시스템 디스크', pct: Math.round(sys.pct) + '%', tone: sysTone }] : []);
    var pcTone = pcItems.some(function (g) { return g.tone === 'bad'; }) ? 'bad' : pcItems.some(function (g) { return g.tone === 'warn'; }) ? 'warn' : 'ok';
    var gpuT = pc && (pc.gpu_temp != null ? pc.gpu_temp : pc.tj_temp);
    Object.assign(pcC, base, chip(pcTone, pcTone === 'bad' ? '확인 필요' : pcTone === 'warn' ? '주의' : '정상'), {
      sub: '제어 PC (Jetson AGX Orin)',
      iconBg: pcTone === 'bad' ? '#FDECEA' : '#EAF1FE', iconFg: pcTone === 'bad' ? '#B42318' : '#1F5FD6',
      hasGauges: !!pc, gauges: gauges,
      rows: !pc ? [row('상태', '값을 받는 중', 'info')] : [
        row('CPU 온도', pc.cpu_temp != null ? Math.round(pc.cpu_temp) + ' °C' : '—', pc.cpu_temp >= 80 ? 'warn' : 'ok'),
        row(pc.gpu_temp != null ? 'GPU 온도' : '칩 온도', gpuT != null ? Math.round(gpuT) + ' °C' : '—', gpuT >= 80 ? 'warn' : 'ok'),
        row('시스템 디스크', sys ? f1(sys.total_gb - sys.used_gb) + ' GB 남음 (' + Math.round(sys.pct) + '% 사용)' : '—', sysTone),
        row('켜진 지', dur(pc.uptime_s), 'info'),
      ],
      hasNote: !!(sys && sys.pct >= 90), note: '시스템 디스크(eMMC)가 ' + (sys ? Math.round(sys.pct) : '') + '% 찼어요. 작업 기록은 SSD에 쓰지만, 시스템 디스크가 차면 ROS 로그·빌드·업데이트가 실패할 수 있어요. 관리자에게 정리를 요청해 주세요.', noteBg: '#FDECEA', noteFg: '#7A1A12',
      hasFoot: true, foot: '75% 이상은 주의, 90% 이상은 위험으로 표시돼요.',
      ctl: ctl('PC 재부팅'),
    });

    // 맨 위 요약
    var sum;
    if (!L) sum = { tone: 'warn', icon: ICON.clock, title: '실데이터를 불러오는 중이에요', desc: '장비 서버와 이 PC에서 값을 가져오고 있어요.' };
    else if (stale) sum = { tone: 'bad', icon: ICON.alert, title: '장비 상태를 읽지 못하고 있어요', desc: fetchErr ? '이 화면의 서버(serve.py)에 닿지 않아요 — tmux aiglass 의 bonding 창을 확인해 주세요.' : '장비 서버의 상태 읽기가 실패해요 — tmux aiglass 의 bonding 창 기록을 확인해 주세요. 아래 값은 마지막으로 받은 값이에요.' };
    else if (restartActive('robot') && RS.robot.kind === 'manual') sum = { tone: 'run', icon: ICON.hand, title: '로봇팔을 수동 조작으로 바꾸는 중이에요', desc: RS.robot.msg };
    else if (restartActive('robot') && RS.robot.kind === 'auto') sum = { tone: 'run', icon: ICON.refresh, title: '로봇팔을 자동 조작으로 바꾸는 중이에요', desc: RS.robot.msg };
    else if (restartActive('robot') || restartActive('camera')) sum = { tone: 'run', icon: ICON.refresh, title: (restartActive('robot') ? '로봇' : '카메라') + ' 드라이버를 다시 시작하는 중이에요', desc: RS[restartActive('robot') ? 'robot' : 'camera'].msg };
    else if (robotManual()) sum = { tone: 'warn', icon: ICON.hand, title: '로봇팔이 수동 조작 모드예요', desc: '로봇 드라이버를 꺼 두었어요 · 작업하려면 로봇팔 카드에서 «자동 조작»으로 바꿔 주세요.' };
    else if (f && f.level !== 'ok') sum = { tone: 'bad', icon: ICON.alert, title: '로봇팔 · ' + f.text, desc: f.hint || '로봇 드라이버(tmux aiglass 창 0)를 확인해 주세요.' };
    else if (cam && cam.state === 'off') sum = { tone: 'bad', icon: ICON.alert, title: '카메라 드라이버가 꺼져 있어요', desc: 'tmux aiglass 창 1(camera)에서 다시 띄워 주세요.' };
    else if (pcTone === 'bad') sum = { tone: 'bad', icon: ICON.alert, title: 'PC를 확인해 주세요', desc: pcItems.filter(function (g) { return g.tone === 'bad'; }).map(function (g) { return g.name + ' ' + g.pct; }).join(' · ') + ' · 관리자에게 정리를 요청해 주세요.' };
    else if (cam && cam.state === 'warming') sum = { tone: 'warn', icon: ICON.thermo, title: '카메라 예열 중이에요', desc: '예열이 끝나면 작업을 시작할 수 있어요 · 약 ' + dur(cam.warm_left) + ' 남음' };
    else if (running) sum = { tone: 'ok', icon: ICON.check, title: '작업이 진행 중이에요', desc: (A.name || '') + ' · ' + ['촬영', '정합', '검증', '본딩'][A.step || 0] + ' 단계' };
    else sum = { tone: 'ok', icon: ICON.check, title: '모든 장비가 정상이에요', desc: '카메라 · 로봇팔 · PC 상태를 실시간으로 확인하고 있어요.' };
    var stt = { ok: ['#E5F4EC', '#0B7A55', '1px solid #E2E7EE'], warn: ['#FFF1DB', '#A15C00', '1.5px dashed #E0B66C'], bad: ['#FDECEA', '#B42318', '1.5px solid #E3A8A3'], run: ['#EAF1FE', '#1F5FD6', '1.5px solid #9DBCF2'] }[sum.tone];
    sum.iconBg = stt[0];
    sum.iconFg = stt[1];
    sum.border = stt[2];

    v.sum = sum;
    v.cards = [camC, rbC, pcC];
    v.navDot = sum.tone === 'bad' ? '#D92D20' : sum.tone === 'warn' ? '#C77700' : '#12A36D';
    v.updated = L ? hms(toClient(L.t)) : '—';
    v.pcOver = { on: false, pct: '0%', left: '' };
    // 확인 창: 드라이버 다시 시작 문구로 (로봇은 «주변에 사람이 없음» 체크가 있어야 버튼이 켜진다 — dc 파일 그대로)
    var DL = {
      camera: { title: '카메라 드라이버를 다시 시작할까요?', desc: '카메라 대기 launch(tmux aiglass 창 1)를 끄고 다시 띄워요.',
        points: ['다시 뜨면 예열(약 10분)을 처음부터 해요', '그동안 촬영과 정합을 할 수 없어요', '작업 중이면 시작하지 않아요'] },
      robot: { title: '로봇 드라이버를 다시 시작할까요?', desc: '로봇 launch(demo_gripper mode:=real, tmux aiglass 창 0)를 끄고 다시 띄워요. 제어박스 전원은 그대로예요.',
        points: ['다시 뜰 때까지 1~2분 로봇을 쓸 수 없어요', '로봇이 움직이거나 작업·토출 중이면 시작하지 않아요', '다시 뜬 뒤 상태가 «정상 · 활성화»인지 확인해 주세요'] },
    };
    // 로봇팔 조작 모드 (2026-11-06): 자동 → 수동 = 드라이버 끄기, 수동 → 자동 = 다시 띄우기 (주변 확인 체크가 있어야)
    var RM = {
      'rm-manual': { title: '수동 조작으로 바꿀까요?', desc: '로봇 드라이버(demo_gripper, tmux aiglass 창 0)를 꺼요. 티치 펜던트 · FR5 화면으로 로봇을 움직일 수 있어요.',
        points: ['수동 조작 중에는 작업 · 토출 테스트 · 홈 복귀를 할 수 없어요', '로봇이 움직이거나 작업 · 토출 중이면 바꾸지 않아요', '드라이버가 꺼지면 토출 차단(E-stop)이 걸려 본딩 토출(퍼지)도 안 돼요 · 자동 조작으로 돌아오면 풀려요'],
        confirm: '수동 조작으로', safe: false },
      'rm-auto': { title: '자동 조작으로 바꿀까요?', desc: '로봇 드라이버를 다시 띄워요 (1~2분). 뜨는 동안 로봇은 움직이지 않아요.',
        points: ['티치 펜던트에서 제어박스를 수동 모드로 바꿨다면 먼저 자동 모드로 돌려 놓아 주세요', '드라이버가 떠도 제어가 안 올라오면 작업자 화면의 [로봇 상태 다시 확인]을 눌러 주세요', '다시 뜬 뒤 상태가 «정상 · 활성화»인지 확인해 주세요'],
        confirm: '자동 조작으로', safe: true },
    };
    var dk = comp.state.dlg;
    if (DL[dk]) v.dlg = Object.assign({}, v.dlg, { title: DL[dk].title, desc: DL[dk].desc, points: DL[dk].points.map(function (t) { return { t: t }; }), confirm: '드라이버 다시 시작' });
    else if (RM[dk]) {
      var rm = RM[dk];
      var okBtn = !rm.safe || comp.state.safe;
      v.dlg = Object.assign({}, v.dlg, { open: true, title: rm.title, desc: rm.desc, points: rm.points.map(function (t) { return { t: t }; }), confirm: rm.confirm,
        needSafe: rm.safe, safeLabel: '로봇팔 주변에 사람이 없고, 작업 영역이 비어 있어요', safe: !!comp.state.safe, iconBg: '#EAF1FE', iconFg: '#1F5FD6',
        btn: okBtn ? { disabled: false, bg: '#1F5FD6', fg: '#FFFFFF', border: '1px solid #1F5FD6', cursor: 'pointer' } : BTN_OFF });
    }
    else v.dlg = Object.assign({}, v.dlg, { open: false });
    return v;
  }

  function restartActive(dev) {
    var r = L && L.ctl && L.ctl.restart && L.ctl.restart[dev];
    return !!(r && (r.phase === 'stopping' || r.phase === 'starting' || r.phase === 'waiting'));
  }
  // 로봇팔 조작 모드 (2026-11-06 사용자 «수동 조작이면 드라이버 종료, 기본 자동») — 서버 ctl.robot_mode
  function robotManual() { var m = L && L.ctl && L.ctl.robot_mode; return !!(m && m.mode === 'manual'); }
  function rsKind(r) { return r && r.kind === 'manual' ? '수동 조작으로 바꾸기' : r && r.kind === 'auto' ? '자동 조작으로 바꾸기' : '드라이버 다시 시작'; }
  var MANUAL_MSG = '로봇팔이 수동 조작 모드예요 — 장비 상태에서 «자동 조작»으로 바꿔 주세요';
  var statusComp = null;          // 장비 상태 화면 컴포넌트 (카드 안 조작 칸에서 확인 창을 열려고)
  // 화면에서 미리 막는 이유 (서버가 다시 검사한다)
  function restartBlock(dev) {
    if (!fresh()) return '실데이터가 끊겨 있어 다시 시작할 수 없어요';
    var J = L.job || {};
    var A = J.auto;
    var f = L.fr5 || {};
    if (A && A.state === 'running') return '작업이 진행 중이라 다시 시작할 수 없어요 (' + A.name + ')';
    if (J.busy) return '장비 작업 중이에요 (' + J.busy.name + ')';
    if (f.job) return '로봇 작업 중이에요 (' + f.job.name + ')';
    if (dev === 'robot') {
      var others = (J.others || []).concat(f.busy || []);
      if (others.length) return '다른 로봇 작업이 돌고 있어요 (' + others.join(', ') + ')';
      if (f.dispense) return '토출 중이에요';
      if (f.moving) return '로봇이 움직이고 있어요';
    }
    if (dev === 'camera' && L.camera && L.camera.busy) return '카메라가 촬영 중이에요';
    return '';
  }

  function installStatus(Comp) {
    var P = Comp.prototype;
    var rv = P.renderVals;
    P.renderVals = function () {
      var v = rv.call(this);
      statusComp = this;
      return isLive() ? statusVals(this, v) : v;
    };
    var ask = P.ask;
    var confirm = P.confirm;
    P.ask = function (dev) {
      if (!isLive()) return ask.apply(this, arguments);
      if (dev === 'pc') return this.setState({ toast: { text: 'PC 재부팅은 이 화면에서 할 수 없어요', until: Date.now() + 3500 } });
      if (restartActive(dev)) return;
      var b = restartBlock(dev);
      if (b) return this.setState({ toast: { text: b, until: Date.now() + 4500 } });
      this.setState({ dlg: dev, safe: false });
    };
    P.confirm = function () {
      if (!isLive()) return confirm.apply(this, arguments);
      var self = this;
      var dev = this.state.dlg;
      if (dev === 'rm-manual' || dev === 'rm-auto') {
        var mode = dev === 'rm-auto' ? 'auto' : 'manual';
        if (mode === 'auto' && !this.state.safe) return;
        var mn = mode === 'auto' ? '자동 조작' : '수동 조작';
        this.setState({ dlg: '', safe: false, toast: { text: mn + '으로 바꾸는 중…', until: Date.now() + 3000 } });
        post('robot-mode', { mode: mode }).then(function () {
          self.setState({ toast: { text: mode === 'auto' ? '자동 조작으로 바꾸고 있어요 · 드라이버가 뜰 때까지 1~2분' : '수동 조작으로 바꾸고 있어요 · 드라이버를 끄는 중', until: Date.now() + 5000 } });
        }).catch(function (e) {
          self.setState({ toast: { text: mn + '으로 못 바꿨어요 · ' + e.message, until: Date.now() + 8000 } });
        });
        return;
      }
      if (!dev || (dev === 'robot' && !this.state.safe)) return;
      var nm = dev === 'robot' ? '로봇 드라이버' : '카메라 드라이버';
      this.setState({ dlg: '', safe: false, toast: { text: nm + ' 다시 시작을 요청하는 중…', until: Date.now() + 3000 } });
      post('restart', { dev: dev }).then(function () {
        self.setState({ toast: { text: nm + '를 다시 시작하고 있어요 · 카드에서 진행을 볼 수 있어요', until: Date.now() + 4000 } });
      }).catch(function (e) {
        self.setState({ toast: { text: nm + ' 다시 시작을 못 했어요 · ' + e.message, until: Date.now() + 8000 } });
      });
    };
  }

  // ---------------------------------------------------------------- 개발자 모드 (Debug): «본딩» 탭의 테스트 본딩 → 실제 토출 테스트
  var TEST_CONFIRM = '토출 테스트를 시작할까요?\n\n로봇이 test 경로(알루미늄 판 위 직선 120 mm, dispense_test_path.csv)로 움직이며 실제로 토출해요.\n' +
    '예전 오차보정 대시보드의 «토출 테스트»와 같아요 (MoveIt 계획 → 실행 전 검사 → 실행).\n\n로봇 주변에 사람이 없고, 판과 노즐이 준비됐는지 확인해 주세요.';
  function testInfo() {
    var f = (L && L.fr5) || {};
    var T = L && L.ctl && L.ctl.test;
    var job = f.job && f.job.stage === 'test' ? f.job : null;
    var running = !!job || !!(T && T.state === 'running');
    var started = job ? job.started : T && T.started;
    return { running: running, stopping: !!((job && job.stopping) || (T && T.stopping)), el: running && started ? Math.max(0, (Date.now() - toClient(started)) / 1000) : 0,
      est: testEst(running && T && T.speed ? T.speed : testSpeed()), last: !running ? T : null, tail: (job && job.tail) || (T && T.tail) || [] };
  }
  // 토출 테스트 속도 (2026-11-05 사용자 «토출 테스트는 속도를 내가 설정할 수 있게») = 작업 설정 test_speed mm/s.
  // 서버(ctl.py · engine.test_label_copy)가 test 경로 label YAML 의 work_speed_m_s 만 바꾼 사본으로 실행한다.
  var TEST_MM = 120;                       // test 경로에서 토출하며 가는 길이 (판 위 직선 가운데 120 mm)
  function fmtSp(v) { var x = Number(v); return (Math.round(x * 10) / 10) + ' mm/s'; }
  function testSpeed() { var s = L && L.ctl && L.ctl.settings; return Number((s && s.test_speed) || 2); }
  function testEst(sp) {                   // 지난 테스트 시간(중앙값, 대부분 2 mm/s)에서 도포 구간만 이 속도로 바꿔 어림
    var past = (L && L.est && L.est.test) || 75;
    return Math.max(15, past - TEST_MM / 2) + TEST_MM / Math.max(0.1, sp || 2);
  }
  function testBlock() {
    if (!fresh()) return '실데이터가 끊겨 있어 시작할 수 없어요';
    if (restartActive('robot') || restartActive('camera')) return '드라이버를 다시 시작하는 중이에요';
    if (robotManual()) return MANUAL_MSG;
    var b = (L.fr5 && L.fr5.block) || [];
    return b.length ? b.join(' · ') : '';
  }

  // 본딩 토출 (퍼지): 서버 ctl.purge 상태
  function purgeInfo() {
    var P = L && L.ctl && L.ctl.purge;
    var run = !!(P && (P.state === 'starting' || P.state === 'on'));
    var el = run && P.on_at ? Math.max(0, (Date.now() - toClient(P.on_at)) / 1000) : 0;
    return { P: P, run: run, el: el, left: run ? Math.max(0, P.seconds - el) : 0 };
  }
  function purgeBlock(comp) {
    if (!fresh()) return '실데이터가 끊겨 있어 시작할 수 없어요';
    if (restartActive('robot') || restartActive('camera')) return '드라이버를 다시 시작하는 중이에요';
    if (testInfo().running) return '토출 테스트 중에는 할 수 없어요';
    var J = L.job || {};
    var f = L.fr5 || {};
    if (J.auto && J.auto.state === 'running') return '작업이 진행 중이라 할 수 없어요 (' + J.auto.name + ')';
    if (J.busy) return '장비 작업 중이에요 (' + J.busy.name + ')';
    if (f.job) return '로봇 작업 중이에요 (' + f.job.name + ')';
    var others = (J.others || []).concat(f.busy || []);
    if (others.length) return '다른 로봇 작업이 돌고 있어요 (' + others.join(', ') + ')';
    if (f.dispense) return '이미 토출 중이에요';
    if (f.interlock || f.estop_released === false) return 'E-stop 차단 중이에요 — 비상정지를 풀어 주세요';
    if (!comp.purgeOk()) return '토출 시간은 1 ~ 600초 사이로 입력해 주세요.';
    if (!comp.state.purgeSafe) return '안전 확인에 체크해야 시작할 수 있어요.';
    return '';
  }

  // 로그 시각에 날짜도 (오늘 기록도 «11-05 14:12:03») — 시연·실데이터 모두
  function mdhms(ts) { var d = new Date(ts); return pad2(d.getMonth() + 1) + '-' + pad2(d.getDate()) + ' ' + hms(ts); }
  // 시각 칸에 날짜(옅게)와 시각(진하게)을 한 줄로 띄어서 나눠 보인다 — 개발자 모드 로그 카드 · 작업자 화면 노즐·압력 기록.
  // dc 칸이 좁아 «11-05 14:59:18»이 두 줄로 접혔다 → 칸을 넓힌다. 칸에는 글자만 넣을 수 있어 색을 따로 줄 수 없으니,
  // 고정폭 글꼴의 앞 5글자(MM-DD)에만 다른 색이 깔리도록 글자 모양 배경(background-clip: text)을 쓴다.
  (function dateTimeStyle() {
    var lg = '#app div[style*="grid-template-columns: 74px 62px 72px"]';                  // 개발자 모드 «최근 10개» 로그
    var nz = '#app div[style*="grid-template-columns: 96px 112px minmax(150px, 1fr)"]';   // 작업자 화면 노즐·압력 기록 (제목 줄 + 각 줄)
    var tone = '{ white-space: pre; color: transparent !important; background-image: linear-gradient(90deg, #7B8594 0 5ch, #2B3442 5ch); ' +
      'background-origin: content-box; -webkit-background-clip: text; background-clip: text; }\n';
    var css = document.createElement('style');
    css.id = 'live-datetime-style';
    css.textContent =
      lg + ' { grid-template-columns: 124px 62px 72px minmax(0, 1fr) !important; }\n' +
      lg + ' > span:first-child ' + tone +
      // 6칸 = [날짜·시각][구분][노즐][압력][본딩 시간 = 줄의 ::after][내용] — 본딩 시간은 압력과 내용 사이 (order)
      nz + ' { grid-template-columns: 140px 112px minmax(140px, 1fr) minmax(100px, 0.8fr) minmax(100px, 0.8fr) minmax(180px, 2fr) !important; }\n' +
      nz + ' > :nth-child(5) { order: 2; }\n' +
      nz + ':has(> [role="columnheader"])::after { content: "본딩 시간"; order: 1; padding: 6px 8px; font-size: 13px; font-weight: 600; color: #5B6573; }\n' +
      nz + ':has(> [role="cell"])::after { content: var(--live-bt, "—"); order: 1; padding: 9px 8px; font-weight: 600; white-space: nowrap; font-variant-numeric: tabular-nums; color: #121722; }\n' +
      nz + ' > [role="cell"]:first-child ' + tone +
      // 제목 «시각» 칸을 «날짜 | 시각»으로: 앞에 «날짜»를 붙이고 그 폭을 값의 «MM-DD + 띄움»(8글자, 14px 고정폭 = 0.6em)과 같게 해서 시각 글자 위에 «시각»이 온다
      nz + ' > [role="columnheader"]:first-child::before { content: "날짜"; display: inline-block; width: calc(14px * 0.6 * 8); }\n' +
      // «구분» 제목을 배지 안 글자(«작업 시작»)와 같은 자리에서 시작 (칸 여백 8px + 배지 여백 10px)
      nz + ' > [role="columnheader"]:nth-child(2) { padding-left: 18px !important; }\n';
    (document.head || document.documentElement).appendChild(css);
  })();
  var DT_GAP = '   ';                                        // 날짜와 시각 사이 (white-space: pre 라 그대로 보임)
  var DT_NONE = '     ';                                     // 날짜를 못 찾으면 그 자리는 비우고 시각 줄은 맞춘다
  function mdTime(ts, t) { var d = new Date(ts); return pad2(d.getMonth() + 1) + '-' + pad2(d.getDate()) + DT_GAP + t; }
  function datedLogs(comp, v) {
    if (v.lp && v.lp.rows) v.lp.rows.forEach(function (r) { if (r.full) r.t = r.full.slice(5, 19); });
    if (v.lg && v.lg.rows) {
      var logs = comp.state.logs || [];
      var used = {};
      v.lg.rows.forEach(function (r) {
        var t = r.t;
        r.t = DT_NONE + DT_GAP + t;
        for (var i = logs.length - 1; i >= 0; i--) {
          var l = logs[i];
          if (!used[l.id] && l.msg === r.msg && hms(l.ts) === t) { used[l.id] = 1; r.t = mdTime(l.ts, t); break; }
        }
      });
    }
    return v;
  }
  // 작업자 화면 노즐·압력 기록: dc 의 rows 는 nzRecs 마지막 6건을 거꾸로 (시각은 HH:MM 그대로)
  // 구분: 실데이터(로봇 실행 기록)는 실행 결과로 — 성공 · 실패 · 중단 (시연의 설정 변경 · 값 확인 · 작업 시작은 그대로)
  var NZ_RES = { ok: ['성공', '#E5F4EC', '#0A6A4A'], fail: ['실패', '#FDECEA', '#B42318'], stop: ['중단', '#FFF1DB', '#8A4B00'] };
  // 로봇 실행 결과(status) → 내용 칸 글자 (엔진 RUN_ST 와 같은 뜻, 구분 칸과 겹치지 않게)
  var RUN_TXT = { FAILED: '로봇 실행 실패', INTERRUPTED: '실행 중 멈춤', INCOMPLETE: '계획 불완전', UNKNOWN: '상태 모름 — 로봇 확인' };
  function datedNzRecs(comp, v) {
    if (!v.nzRec || !v.nzRec.rows) return v;
    var recs = (comp.state.nzRecs || []).slice(-6).reverse();
    v.nzRec.rows.forEach(function (r, k) {
      var rec = recs[k];
      r.t = rec && rec.ts ? mdTime(rec.ts, r.t) : DT_NONE + DT_GAP + r.t;
      var t = rec && NZ_RES[rec.res];
      if (t) { r.kind = t[0]; r.kBg = t[1]; r.kFg = t[2]; }
      // «본딩 시간» 칸 (2026-11-06 사용자): dc 표는 5칸 고정이라 줄의 배경 스타일 값에 CSS 변수로 실어 보내고 줄의 ::after 가 6번째 칸으로 그린다
      var bt = rec && rec.dur > 0 ? fmtS(rec.dur) : '—';
      r.bg = (r.bg || 'transparent') + '; --live-bt: ' + JSON.stringify(bt);
    });
    return v;
  }

  // 실제 조작(본딩 토출 · 토출 테스트 · 드라이버 다시 시작)이 바뀔 때 개발자 모드 «로그»에 남긴다 (화면을 연 뒤의 변화만)
  // (예전: 화면을 연 뒤 본딩 토출 · 토출 테스트 · 드라이버 다시 시작이 바뀌면 [실장비] 줄 — 이제 서버 이벤트 기록(events.py)에 다 들어온다)
  function liveLog(comp) { syncLogs(comp); }


  function debugVals(comp, v) {
    // «카메라» 탭의 [테스트 촬영] = 실제 카메라로 현재 상태 촬영 (3D + 2D — 아래 «현재 상태 촬영» 카드와 같음, 2026-11-05)
    var CKS = L && L.ctl && L.ctl.cam;
    if (v.cam && CKS) {
      var ck = CKS.check, crun = !!(ck && ck.state === 'running'), cb = crun ? '' : camBlock();
      v.cam = Object.assign({}, v.cam, {
        capBtn: crun || cb ? { disabled: true, bg: '#EEF1F5', fg: '#6B7585', border: '1px solid #E2E7EE', cursor: 'not-allowed' }
          : { disabled: false, bg: '#FFFFFF', fg: '#121722', border: '1.5px solid #C9D1DB', cursor: 'pointer' },
        capMeta: crun ? '실제 카메라 촬영 중 · ' + Math.max(0, Math.round((Date.now() - toClient(ck.started)) / 1000)) + '초'
          : ck ? '마지막 실제 촬영 ' + hms(toClient(ck.ended)) + ' · ' + ck.msg : '실제 카메라 · 3D + 2D · 결과는 아래 «현재 상태 촬영»',
        hasLock: !!cb, lock: cb ? '촬영할 수 없어요 · ' + cb : '',
      });
    }
    var bt = v.bt;
    if (!bt) return v;
    // 본딩 토출 칸 → 실제 디스펜서
    var pi = purgeInfo();
    var PG = pi.P;
    var plock = pi.run ? '' : purgeBlock(comp);
    var pdone = PG && PG.state === 'done';
    var ptone = pi.run ? ['#FFF1DB', '#8A4B00'] : PG ? (pdone ? ['#E5F4EC', '#0A6A4A'] : ['#FDECEA', '#B42318']) : ['#F0F2F5', '#4A5565'];
    var pfr = function (x) { return (Math.max(0, Math.min(1, x)) * 100).toFixed(1) + '%'; };
    if (v.pg) {
      v.pg = Object.assign({}, v.pg, {
        chip: pi.run ? (PG.state === 'starting' ? '준비 중' : '토출 중') : PG ? (pdone ? '완료 · ' + hms(toClient(PG.ended)) : PG.state === 'stopped' ? '중지됨' : '실패') : '대기',
        chipBg: ptone[0], chipFg: ptone[1],
        busy: pi.run,
        action: function () { return purgeInfo().run ? comp.purgeStop() : comp.purgeStart(); },
        btn: pi.run ? { disabled: !!PG.stopping, bg: '#FFFFFF', fg: '#B42318', border: '1.5px solid #E3A8A3', cursor: PG.stopping ? 'not-allowed' : 'pointer' }
          : plock ? { disabled: true, bg: '#EEF1F5', fg: '#6B7585', border: '1px solid #E2E7EE', cursor: 'not-allowed' }
          : { disabled: false, bg: '#1F5FD6', fg: '#FFFFFF', border: '1px solid #1F5FD6', cursor: 'pointer' },
        icon: pi.run ? 'M7 7h10v10H7z' : v.pg.icon,
        btnLabel: pi.run ? (PG.stopping ? '멈추는 중…' : '토출 중지') : (comp.purgeOk() ? comp.state.purgeSec + '초 ' : '') + '토출 시작',
        showProg: pi.run || !!PG,
        progBg: pi.run ? '#FFF7EA' : pdone ? '#F5FBF8' : '#FFF6F5',
        progBorder: pi.run ? '1px solid #F3DDB5' : pdone ? '1px solid #CFE8DA' : '1px solid #F1C9C4',
        progFg: pi.run ? '#8A4B00' : pdone ? '#0A6A4A' : '#B42318',
        big: pi.run ? (PG.state === 'starting' ? '준비' : pi.left >= 60 ? Math.floor(pi.left / 60) + ':' + pad2(Math.ceil(pi.left % 60)) : Math.ceil(pi.left) + '초') : PG ? (pdone ? '완료' : PG.state === 'stopped' ? '중지' : '실패') : '',
        sub: pi.run ? (PG.state === 'starting' ? '디스펜서에 연결하는 중 · 실제 디스펜서' : PG.seconds + '초 중 ' + Math.floor(pi.el) + '초 지남 · 실제 디스펜서') : PG ? PG.msg + ' · ' + mdhms(toClient(PG.started)) : '',
        pct: pi.run ? pfr(pi.el / PG.seconds) : PG ? (pdone ? '100%' : pfr((PG.el || 0) / PG.seconds)) : '0%',
        bar: pi.run ? '#C77700' : pdone ? '#0B7A55' : '#D92D20',
        hasLock: !!plock, lock: plock,
      });
    }
    var t = testInfo();
    var block = t.running ? '' : testBlock();
    var last = t.last;
    var lastOk = last && last.state === 'done';
    var c = t.running ? ['#EAF1FE', '#1748A8'] : last ? (lastOk ? ['#E5F4EC', '#0A6A4A'] : ['#FDECEA', '#B42318']) : ['#F0F2F5', '#4A5565'];
    var noop = function () {};
    var dl = L && L.job && L.job.disp_last;
    var f = (L && L.fr5) || {};
    // 머리 줄의 카메라 · 로봇팔 표시는 실제 상태로 (나머지 탭은 시연 데이터)
    var TN = { ok: ['#E5F4EC', '#0A6A4A'], run: ['#EAF1FE', '#1748A8'], warn: ['#FFF1DB', '#8A4B00'], bad: ['#FDECEA', '#B42318'] };
    if (v.hdr && L) {
      var fc = fr5Chip(L.fr5);
      var rk = t.running ? 'run' : fc[0];
      var cm = L.camera;
      var ck = !cm ? 'warn' : cm.state === 'off' ? 'bad' : cm.state === 'warming' ? 'warn' : cm.state === 'busy' ? 'run' : 'ok';
      v.hdr = Object.assign({}, v.hdr, { robot: t.running ? '토출 테스트 중' : fc[1], robotBg: TN[rk][0], robotFg: TN[rk][1],
        cam: cm ? cm.label : '상태 모름', camBg: TN[ck][0], camFg: TN[ck][1] });
    }
    var sp = testSpeed(), T0 = L && L.ctl && L.ctl.test;
    var spShown = t.running && T0 && T0.speed ? T0.speed : sp;     // 도는 중이면 그 테스트가 쓴 속도
    var CJ = L && L.ctl && L.ctl.job;
    var spOff = t.running ? '테스트 중 고정' : !fresh() ? '연결 끊김' : CJ && CJ.state === 'running' ? '작업 중 고정' : '';   // 칸이 좁아 짧게
    var spStep = function (d) {
      var x = Math.round(Math.min(20, Math.max(0.5, testSpeed() + d)) * 10) / 10;
      if (spOff || x === testSpeed()) return;
      post('settings', { test_speed: x }).then(function () {
        if (L && L.ctl && L.ctl.settings) L.ctl.settings.test_speed = x;
        toast(comp, '토출 테스트 속도 ' + fmtSp(x) + ' · 다음 토출 테스트부터');
      }).catch(function (e) { toast(comp, '속도를 못 바꿨어요 · ' + e.message, 7000); });
    };
    v.bt = Object.assign({}, bt, {
      chip: t.running ? (t.stopping ? '정지하는 중' : '토출 테스트 중 · ' + fmtS(t.el)) : last ? (lastOk ? '완료 · ' + hms(toClient(last.ended)) : '실패 · ' + (last.status || last.state)) : '대기',
      chipBg: c[0], chipFg: c[1],
      targets: comp.seg([{ id: 'test', t: 'test 경로 · 판 위 직선 120 mm' }], 'test', noop),
      // 속도 = 작업 설정 test_speed (아래 «토출 속도» 줄). 실행기는 label YAML work_speed_m_s 를 쓰고 CSV 의 speed_mm_s 칸(3.3)은 안 쓴다
      // (2026-11-05 사용자 «TCP 속도 자릿수» 확인 때 3.3 표시를 바로잡음).
      modes: comp.seg([{ id: 'wet', t: '실제 토출 (' + fmtSp(spShown) + ')' }], 'wet', noop),
      busy: t.running, isPad: false,
      action: function () { return t.running ? comp.testStop() : comp.testStart(); },
      btn: t.running ? { disabled: !!t.stopping, bg: '#B42318', fg: '#FFFFFF', border: '1px solid #B42318', cursor: t.stopping ? 'not-allowed' : 'pointer' }
        : block ? { disabled: true, bg: '#EEF1F5', fg: '#6B7585', border: '1px solid #E2E7EE', cursor: 'not-allowed' }
        : { disabled: false, bg: '#1F5FD6', fg: '#FFFFFF', border: '1px solid #1F5FD6', cursor: 'pointer' },
      btnLabel: t.running ? (t.stopping ? '정지하는 중…' : '토출 테스트 정지') : '토출 테스트 시작',
      meta: t.running ? fmtS(t.el) + ' / 예상 ' + fmtS(t.est) + (f.dispense ? ' · 토출 중' : '') + (t.tail.length ? ' · ' + String(t.tail[t.tail.length - 1]).slice(0, 60) : '')
        : last ? '마지막 ' + hms(toClient(last.started)) + (last.speed ? ' · ' + fmtSp(last.speed) : '') + ' · ' + (last.status || last.state)
        : '실제 로봇 · 실제 토출 · ' + fmtSp(sp) + ' · 예상 ' + fmtS(t.est),
      hasLock: !t.running && !!block, lock: block,
      nzNote: '작업 설정 값 · 압력은 손잡이로',     // 칸이 좁아 길면 «노즐 · 압력» 제목이 꺾인다
      // 노즐 · 압력 = 작업 설정 값 (작업 화면과 같음), ± 로 바꾸면 저장 · 기록 (2026-11-05 사용자 «설정한 값이 반영되어 저장»)
      nzCtl: (bt.nzCtl || []).map(function (r, k) {
        var STn = (L && L.ctl && L.ctl.settings) || {};
        var nlock = !STn.nozzle || t.running || pi.run || !!(L.ctl.job && L.ctl.job.state === 'running');
        if (k === 0) {
          var list = comp.cfg().nozzles || [], zi = -1;
          list.forEach(function (z, q) { if (z.g === STn.nozzle) zi = q; });
          return Object.assign({}, r, { v: STn.nozzle || '—', sub: nzOf(STn.nozzle).id ? '안지름 ' + nzOf(STn.nozzle).id.toFixed(2) + ' mm' : '작업 설정',
            decOff: nlock || zi === 0, incOff: nlock || zi === list.length - 1,
            dec: function () { stepNozzleLive(comp, -1, list); }, inc: function () { stepNozzleLive(comp, 1, list); } });
        }
        var pv = curPressure();
        return Object.assign({}, r, { v: pv == null ? '—' : pv + ' kPa', sub: pv == null ? '' : (pv / 100).toFixed(2) + ' bar' + (pDraft.v != null ? ' · 저장 중' : ''),
          decOff: nlock || !(pv > 50), incOff: nlock || !(pv < 700),
          dec: function () { stepPressureLive(comp, -10); }, inc: function () { stepPressureLive(comp, 10); } });
      }).concat([Object.assign({}, (bt.nzCtl || [])[1] || {}, {
        k: '토출 속도 (테스트)', v: fmtSp(sp), dec: function () { spStep(-0.5); }, inc: function () { spStep(0.5); },
        decOff: !!spOff || sp <= 0.5, incOff: !!spOff || sp >= 20,
        sub: spOff || '토출 테스트에만',     // 본딩 경로는 label YAML 속도 · 0.5 ~ 20 mm/s, 0.5 씩
        decLabel: '토출 테스트 속도 0.5 mm/s 줄이기', incLabel: '토출 테스트 속도 0.5 mm/s 늘리기' })]),
    });
    return v;
  }

  // ---------------------------------------------------------------- 개발자 모드 들어가기 비밀번호 창 (작업자 화면 · 장비 상태 — 같은 dc 코드)
  // 2026-11-06 사용자 «비밀번호 바꾸는 곳이 필요»: dc 는 입력값을 그 자리에서 '1234' 와 비교했다 → 실데이터면 [확인]이 서버(POST /api/ctl/dev-pin)에 물어
  // 맞으면 [개발자 모드 열기]를 보인다 (5번 틀리면 30초 — 서버가 센다). 맞은 뒤 2분 안에 연 개발자 화면만 잠금 없이 시작 (DEV_AUTH).
  var DEV_AUTH = { until: 0 };
  function pinGate(P) {
    var rv = P.renderVals, pi = P.pinInput, pk = P.pinKey, ps = P.pinSubmit, cp = P.closePin;
    if (typeof rv !== 'function' || typeof ps !== 'function') return;
    if (typeof pi === 'function') P.pinInput = function () { this.__pinOk = false; return pi.apply(this, arguments); };
    if (typeof cp === 'function') P.closePin = function () { this.__pinOk = false; return cp.apply(this, arguments); };
    if (typeof pk === 'function') {
      P.pinKey = function (e) {
        if (!isLive()) return pk.apply(this, arguments);
        if (e && e.key === 'Enter') {
          if (e.preventDefault) e.preventDefault();
          if (this.__pinOk) this.focusLater(e, '[data-pin-go]'); else this.pinSubmit();
        }
      };
    }
    P.pinSubmit = function () {
      if (!isLive()) return ps.apply(this, arguments);
      var me = this, s = this.state;
      if (s.pinLockUntil > Date.now() || me.__pinOk || me.__pinBusy) return;
      if (!s.pin) { this.setState({ pinErr: '비밀번호를 입력해 주세요.' }); return; }
      me.__pinBusy = true;
      post('dev-pin', { pin: s.pin }).then(function (r) {
        me.__pinBusy = false;
        if (r && r.ok) {
          me.__pinOk = true;
          DEV_AUTH.until = Date.now() + 120000;
          me.setState({ pinErr: '', pinTries: 0 });
          setTimeout(function () { var a = document.querySelector('[data-pin-go]'); if (a) a.focus(); }, 0);
        } else if (r && r.locked) {
          me.setState({ pinTries: 0, pin: '', pinErr: '', pinLockUntil: Date.now() + r.wait * 1000 });
        } else {
          var n = (r && r.tries) || 1;
          me.setState({ pinTries: n, pin: '', pinErr: '비밀번호가 맞지 않아요. (' + n + '/5)' });
        }
      }).catch(function (e) {
        me.__pinBusy = false;
        me.setState({ pinErr: '비밀번호를 확인하지 못했어요 · ' + e.message });
      });
    };
    P.renderVals = function () {
      var v = rv.apply(this, arguments);
      if (isLive() && v && v.pinv) {
        var ok = !!this.__pinOk, s = this.state, blocked = s.pinLockUntil > Date.now(), PI = (L && L.ctl && L.ctl.pin) || {};
        v.pinv = Object.assign({}, v.pinv, { ok: ok, notOk: !ok,
          border: ok ? '1.5px solid #0B7A55' : s.pinErr ? '1.5px solid #D92D20' : '1.5px solid #C3CCD7',
          msg: blocked ? v.pinv.msg : ok ? '비밀번호가 맞아요 · [개발자 모드 열기]를 눌러 주세요' : this.__pinBusy ? '확인하는 중…' : s.pinErr,
          msgFg: ok ? '#0A6A4A' : blocked || s.pinErr ? '#B42318' : '#4A5565',
          hint: '5번 틀리면 30초 동안 입력할 수 없어요' + (PI.default ? ' · 아직 처음 비밀번호예요 — 개발자 모드 «PC · 네트워크» 탭에서 바꿔 주세요' : '') });
      }
      return v;
    };
  }

  function installDebug(Comp) {
    var P = Comp.prototype;
    stpCfg(P);
    nzCfg(P);                                            // 노즐 목록도 작업자 화면과 같게 (20 ~ 24G — 2026-11-06)
    var rv = P.renderVals;
    var init = P.init;
    if (typeof init === 'function') {
      // 시연 본딩이 «본딩 중»으로 시작하지 않게 (실제 토출 테스트와 헷갈리지 않도록)
      P.init = function () {
        var s = init.apply(this, arguments);
        if (isLive() && s) { s.bondRun = false; s.bondPause = false; s.bondP = 0; s.logs = []; }   // 로그는 시연 대신 장비 이벤트 (syncLogs)
        // 실데이터: 작업자 화면 · 장비 상태의 비밀번호 창에서 방금 서버 확인을 받고 들어온 때만 열린 채로 시작 (주소 #/Debug 로 바로 열면 잠금 화면 — 2026-11-06)
        if (isLive() && s) { s.auth = DEV_AUTH.until > Date.now(); DEV_AUTH.until = 0; }
        // «정합» 탭 그래프의 «RMS 수렴»은 뺐다 (2026-11-05 사용자) → 처음에 «점수 이력»
        if (s && s.chart && s.chart.align && s.chart.align.m === 'rms') s.chart = Object.assign({}, s.chart, { align: Object.assign({}, s.chart.align, { m: 'score' }) });
        return s;
      };
    }
    var wl = P.withLogs;
    if (typeof wl === 'function') {
      // 실데이터: 시연 로그 줄(카메라 · 정합 · 본딩 시뮬레이션)은 버리고 이 화면의 인증 · 권한 줄만 (나머지는 서버 이벤트)
      P.withLogs = function (st, entries) {
        if (!isLive()) return wl.apply(this, arguments);
        var keep = (entries || []).filter(function (e) { return e && (e[1] === 'auth' || e[1] === 'perm'); });
        if (!keep.length) return { logs: st.logs, seq: st.seq };
        this.__evKey = null;                                 // dc 가 1000줄로 자르면 다음 tick 에 다시 합침
        return wl.call(this, st, keep);
      };
    }
    var pinSubmit = P.pinSubmit;
    if (typeof pinSubmit === 'function') {
      // 실데이터: 비밀번호는 서버가 확인 (POST /api/ctl/dev-pin — SSD 에 해시, «PC · 네트워크» 탭에서 바꿈, 2026-11-06).
      // dc 의 cfg().PIN(1234)은 시연 화면에서만. 5번 틀리면 30초 잠금도 서버가 센다 (다른 PC · 새로고침으로 넘을 수 없게)
      P.pinSubmit = function () {
        if (!isLive()) return pinSubmit.apply(this, arguments);
        var me = this, s = this.state, now = Date.now();
        if (s.lockUntil > now || s.auth || me.__pinBusy) return;
        if (!s.pin) { this.setState({ pinErr: '비밀번호를 입력해 주세요.' }); return; }
        me.__pinBusy = true;
        post('dev-pin', { pin: s.pin }).then(function (r) {
          me.__pinBusy = false;
          var t = Date.now(), st = me.state;
          if (r && r.ok) {
            me.log([['INFO', 'auth', '개발자 인증 성공', '자동잠금=' + st.autoMin + '분']], { auth: true, pin: '', pinErr: '', tries: 0, sessEnd: t + st.autoMin * 60000 });
          } else if (r && r.locked) {
            me.log([['WARN', 'auth', '비밀번호 5회 오류 · ' + r.wait + '초 동안 입력 잠금', '']], { tries: 0, pin: '', lockUntil: t + r.wait * 1000, pinErr: '' });
          } else {
            var n = (r && r.tries) || 1;
            me.log([['WARN', 'auth', '비밀번호 오류 (' + n + '/5)', '']], { tries: n, pin: '', pinErr: '비밀번호가 맞지 않아요. (' + n + '/5)' });
          }
        }).catch(function (e) {
          me.__pinBusy = false;
          me.setState({ pin: '', pinErr: '비밀번호를 확인하지 못했어요 · ' + e.message });
        });
      };
    }
    var setChart = P.setChart;
    if (typeof setChart === 'function') {
      P.setChart = function (tab, patch) {
        if (tab === 'align' && patch && patch.m === 'rms') return;       // 지운 그래프는 고를 수 없게
        return setChart.apply(this, arguments);
      };
    }
    P.renderVals = function () {
      var v = rv.call(this);
      // 탭이 바뀌면 아래 덧붙인 칸(상세 화면 · 고급 정합 설정)도 그 탭에 맞게 다시 그린다
      if (this.state && this.state.tab !== dbgTab) { dbgTab = this.state.tab; setTimeout(extraRender, 0); }
      if (isLive() && v && v.lg && typeof v.lg.clear === 'function') {
        // 로그 [지우기]: 서버 이벤트는 지울 수 없으니 «여기까지 지움» 번호를 기억 (전체 또는 지금 탭 모듈)
        var st0 = this.state, oc = v.lg.clear, mods0 = ((this.cfg().tabMods || {})[st0.tab] || []);
        v.lg = Object.assign({}, v.lg, { clear: function () {
          if (st0.logScope === 'all' || !mods0.length) EVS.clrAll = EVS.seq; else mods0.forEach(function (m) { EVS.clrMod[m] = EVS.seq; });
          oc();
        } });
      }
      if (isLive() && v) {
        var lk = !!v.locked;                                  // 비밀번호 화면이면 아래 칸(상세 화면 등)도 숨김
        if (lk !== dbgLocked) { dbgLocked = lk; setTimeout(extraRender, 0); }
        if (v.lockv) {                                        // 잠금 화면 안내: 시연 비밀번호 대신 (처음 비밀번호 그대로면 바꾸라고)
          var pinI = (L && L.ctl && L.ctl.pin) || {};
          v.lockv = Object.assign({}, v.lockv, { hint: '5번 틀리면 30초 동안 입력할 수 없어요' +
            (pinI.default ? ' · 아직 처음 비밀번호예요 — 들어가서 «PC · 네트워크» 탭에서 바꿔 주세요' : '') });
        }
        if (v.tabs) v.tabs = robotTabs(this, v.tabs);         // 탭 줄에 «로봇팔» (본딩 다음) · «작업자 설정» 뺌
        if (this.state.tab === 'perm' && !this.__permFix && typeof this.setTab === 'function') {
          var me = this;
          this.__permFix = true;
          setTimeout(function () { me.__permFix = false; me.setTab('logs'); }, 0);
        }
      }
      // «검증» 탭 그래프 카드(«<부품> 경로-표면 편차» · 여유 거리)는 뺐다 (2026-11-05 사용자 «이거 제거» — 시연 값이라 실장비와 무관)
      if (v && v.ch && this.state.tab === 'post') v.ch = Object.assign({}, v.ch, { show: false });
      // «카메라» 탭의 «촬영 상태 · 3D 점군 (PCD)» 카드(시연 그림)도 뺐다 (2026-11-05 사용자) — 실제 촬영은 아래 «현재 상태 촬영» · «촬영 PCD»
      if (v && v.viz && this.state.tab === 'camera') v.viz = Object.assign({}, v.viz, { show: false });
      // «정합» 탭 그래프: «RMS 수렴» 선택지를 뺀다 (예전 상태가 남아 있으면 «점수 이력»으로 바꿈)
      if (v && v.ch && v.ch.metrics && this.state.tab === 'align') {
        v.ch = Object.assign({}, v.ch, { metrics: v.ch.metrics.filter(function (o) { return o.t !== 'RMS 수렴'; }) });
        if (/ RMS 수렴$/.test(v.ch.title || '') && !this.__rmsFix && typeof setChart === 'function') {
          var self = this;
          this.__rmsFix = true;
          setTimeout(function () { self.__rmsFix = false; setChart.call(self, 'align', { m: 'score' }); }, 0);
        }
      }
      return datedLogs(this, isLive() ? debugVals(this, v) : v);
    };
    var dtick = P.tick;
    if (typeof dtick === 'function') {
      P.tick = function () {
        dtick.apply(this, arguments);
        if (isLive()) { liveLog(this); syncDbgNz(this); }
      };
    }
    var pcap = P.capture;
    P.capture = function () {                       // 실데이터: 시연 촬영 대신 실제 카메라 현재 상태 촬영
      if (!isLive()) return pcap.apply(this, arguments);
      if (!(L && L.ctl && L.ctl.cam)) return toast(this, '서버(serve.py)를 다시 띄우면 실제 촬영이 켜져요', 5000);
      camCheck(this);
      setTimeout(function () { var el = document.getElementById('live-camcheck'); if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' }); }, 120);
    };
    var pstart = P.purgeStart;
    var pstop = P.purgeStop;
    P.purgeStart = function () {
      if (!isLive()) return pstart.apply(this, arguments);
      var self = this;
      if (purgeInfo().run) return;
      var b = purgeBlock(this);
      if (b) return say(this, b, 6000);
      var sec = this.state.purgeSec;
      if (!window.confirm('본딩액을 ' + sec + '초 동안 실제로 토출할까요?\n\n로봇은 움직이지 않고 디스펜서(ML-6000X)만 켜요.\n노즐 아래 받침 용기를 확인해 주세요. [토출 중지]로 언제든 멈출 수 있어요.')) return;
      say(this, '본딩 토출을 요청하는 중…', 3000);
      post('purge', { seconds: sec }).then(function () { say(self, '본딩 토출을 시작했어요 · ' + sec + '초', 4000); })
        .catch(function (e) { say(self, '본딩 토출을 시작하지 못했어요 · ' + e.message, 9000); });
    };
    P.purgeStop = function () {
      if (!isLive()) return pstop.apply(this, arguments);
      var self = this;
      post('purge-stop').then(function () { say(self, '본딩 토출을 멈췄어요', 4000); })
        .catch(function (e) { say(self, '멈춤 요청을 보내지 못했어요 · 비상정지 버튼을 쓰세요 · ' + e.message, 10000); });
    };
    var start = P.testStart;
    var stop = P.testStop;
    var say = function (comp, text, ms) { comp.setState({ toast: { text: text, until: Date.now() + (ms || 4000) } }); };
    P.testStart = function () {
      if (!isLive()) return start.apply(this, arguments);
      var self = this;
      var t = testInfo();
      if (t.running) return;
      var b = testBlock();
      if (b) return say(this, b, 6000);
      if (!window.confirm(TEST_CONFIRM)) return;
      say(this, '토출 테스트를 요청하는 중…', 3000);
      post('dispense-test').then(function () {
        say(self, '토출 테스트를 시작했어요 · 멈추려면 [토출 테스트 정지]나 비상정지 버튼', 5000);
      }).catch(function (e) { say(self, '토출 테스트를 시작하지 못했어요 · ' + e.message, 9000); });
    };
    P.testStop = function () {
      if (!isLive()) return stop.apply(this, arguments);
      var self = this;
      say(this, '정지를 요청하는 중…', 3000);
      post('stop').then(function () { say(self, '정지를 보냈어요 (토출 OFF · 동작 취소)', 5000); })
        .catch(function (e) { say(self, '정지를 보내지 못했어요 · 비상정지 버튼을 쓰세요 · ' + e.message, 10000); });
    };
    ['pickTestTarget', 'pickTestMode'].forEach(function (k) {
      var o = P[k];
      if (typeof o === 'function') P[k] = function () { if (!isLive()) return o.apply(this, arguments); };
    });
    ['bondStart'].forEach(function (k) {
      var o = P[k];
      if (typeof o === 'function') P[k] = function () { if (!isLive()) return o.apply(this, arguments); say(this, '이 버튼은 시연 기능이에요 · 실장비는 [토출 테스트]만 연결돼 있어요', 5000); };
    });
  }

  // ---------------------------------------------------------------- 작업 화면 그림 (StageView): 작업자 화면에서는 시뮬레이션 수치를 숨긴다
  // 작업 화면 그림의 오른쪽 크게 보기(d)를 비운다: 그림(경로·외곽선 등 SVG path)과 범례·단계 칩을 지우고 안내 한 줄만
  function blankDetail(v) {
    var d = v.d;
    if (!d) return;
    Object.keys(d).forEach(function (k) {
      var x = d[k];
      if (k === 'vb') return;
      if (typeof x === 'string' && /^\s*M/.test(x)) d[k] = '';
      else if (x && typeof x === 'object' && !Array.isArray(x)) { if (typeof x.d === 'string') x.d = ''; if (typeof x.t === 'string') x.t = ''; }
    });
    Object.assign(d, { noTxt: '', name: '', mode: '선택한 부품이 없어요', modeFg: '#4A5565', sub: '왼쪽 지그 그림에서 부품을 누르면 여기에 본딩 경로가 보여요',
      hasSteps: false, hasAlert: false, hasVAlert: false });
    v.hasLegend = false;
    v.capDet = false;
    v.showCoords = false;
  }
  // ---- 본딩 중 실제 경로 · 로봇 위치 (2026-11-05 사용자 «로봇팔이 실제로 가는 경로와 화면 경로를 같게»)
  // dc 그림은 CAD 테두리 중심선 + 예상 시간으로 움직이는 점이라 실제와 달랐다 (temple 중앙 2 mm · 90% 9 mm 차이).
  //   경로 = 이번 보정 결과의 path<N>_corrected.csv (승인본과 x·y 같음, 로봇 base mm) — GET /out/<결과>/path<N>_corrected.csv
  //   로봇 위치 = /api/fr5/joints (관절값) + /api/fr5/model (URDF) 로 dispenser_tcp 정기구학 (실행기 tcp_reference 와 0.000 mm 일치 확인)
  //   그림 좌표: CSV 머리말의 «로봇 = R·CAD + t» → CAD = Rᵀ(로봇 − t) → 그림 (x, y) = (CAD x, −CAD y)  (지그 1028 위에서 본 모습, 경로4 로 확인)
  //   진행 = 로봇 위치에서 가장 가까운 경로 점 (앞으로만 찾다가 4 mm 넘게 벗어나면 전체에서) — 그 점까지가 «바른 경로»
  var RP = { key: '', data: null, loading: false, model: null, chain: null, mLoading: false, tcp: null, tcpAt: 0, idx: 0, wantAt: 0, polling: false };
  function rpModel() {
    if (RP.model || RP.mLoading) return;
    RP.mLoading = true;
    fetch('/api/fr5/model').then(function (r) { return r.json(); }).then(function (m) {
      var by = {}, chain = [], link = m && m.tcp;
      (m.joints || []).forEach(function (j) { by[j.child] = j; });
      while (link && by[link]) { chain.unshift(by[link]); link = by[link].parent; }
      if (chain.length) { RP.model = m; RP.chain = chain; }
    }).catch(function () {}).then(function () { RP.mLoading = false; });
  }
  function mmul(A, B) {
    var C = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]];
    for (var i = 0; i < 3; i++) for (var k = 0; k < 4; k++) C[i][k] = A[i][0] * B[0][k] + A[i][1] * B[1][k] + A[i][2] * B[2][k] + (k === 3 ? A[i][3] : 0);
    return C;
  }
  function fkTcp(q) {                                   // → 로봇 base 의 dispenser_tcp (mm) — URDF: 원점(xyz·rpy) 뒤 축 회전
    var T = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
    for (var n = 0; n < RP.chain.length; n++) {
      var j = RP.chain[n], r = j.rpy || [0, 0, 0], x = j.xyz || [0, 0, 0];
      var cr = Math.cos(r[0]), sr = Math.sin(r[0]), cp = Math.cos(r[1]), sp = Math.sin(r[1]), cy = Math.cos(r[2]), sy = Math.sin(r[2]);
      T = mmul(T, [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, x[0]], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, x[1]], [-sp, cp * sr, cp * cr, x[2]], [0, 0, 0, 1]]);
      if (j.type === 'revolute' || j.type === 'continuous') {
        var a = j.axis || [0, 0, 1], al = Math.hypot(a[0], a[1], a[2]) || 1, ax = a[0] / al, ay = a[1] / al, az = a[2] / al;
        var th = q[j.name];
        if (typeof th !== 'number' || !isFinite(th)) return null;
        var c = Math.cos(th), s = Math.sin(th), C1 = 1 - c;
        T = mmul(T, [[c + ax * ax * C1, ax * ay * C1 - az * s, ax * az * C1 + ay * s, 0], [ay * ax * C1 + az * s, c + ay * ay * C1, ay * az * C1 - ax * s, 0], [az * ax * C1 - ay * s, az * ay * C1 + ax * s, c + az * az * C1, 0], [0, 0, 0, 1]]);
      }
    }
    return [T[0][3] * 1000, T[1][3] * 1000, T[2][3] * 1000];
  }
  function rpPoll() {                                   // 본딩 그림이 보이는 동안만 관절값을 0.25초마다
    if (RP.polling) return;
    RP.polling = true;
    (function tick() {
      if (Date.now() - RP.wantAt > 3000 || page() !== 'main') { RP.polling = false; return; }
      fetch('/api/fr5/joints').then(function (r) { return r.json(); }).then(function (d) {
        var j = d && d.joints;
        if (!j || !RP.chain || d.fresh === false) return;
        var q = {};
        (j.names || []).forEach(function (n, i) { q[n] = j.position[i]; });
        var p = fkTcp(q);
        if (p) { RP.tcp = p; RP.tcpAt = Date.now(); }
      }).catch(function () {}).then(function () { setTimeout(tick, 250); });
    })();
  }
  function rpParse(txt) {
    var lines = txt.split(/\r?\n/), R = null, t = null, cols = null, pts = [];
    lines.forEach(function (l) {
      if (!l) return;
      if (l.charAt(0) === '#') {
        var m = /R=\[\[([^\]]+)\],\s*\[([^\]]+)\],\s*\[([^\]]+)\]\]\s+t=\(([^)]+)\)/.exec(l);
        if (m && !R) { R = [m[1], m[2], m[3]].map(function (s) { return s.split(',').map(Number); }); t = m[4].split(',').map(function (s) { return parseFloat(s); }); }
        return;
      }
      var c = l.split(',');
      if (!cols) { cols = {}; c.forEach(function (k, i) { cols[k.trim()] = i; }); return; }
      var p = [+c[cols.x], +c[cols.y], +c[cols.z]];
      if (!isFinite(p[0]) || !isFinite(p[1])) return;
      pts.push({ l: c[cols.label], ty: c[cols.type], d: c[cols.dispense] === '1', p: p });
    });
    if (!R || !t || !pts.length) return false;
    var svg = function (p) {                            // CAD = Rᵀ(p − t) → 그림 (CAD x, −CAD y)
      var d0 = p[0] - t[0], d1 = p[1] - t[1], d2 = p[2] - t[2];
      return [R[0][0] * d0 + R[1][0] * d1 + R[2][0] * d2, -(R[0][1] * d0 + R[1][1] * d1 + R[2][1] * d2)];
    };
    var bondLen = 0, labels = {};
    pts.forEach(function (o, i) {
      o.s = svg(o.p);
      var b = pts[i + 1];
      o.bond = !!(b && o.d && b.d && o.l === b.l);            // o → 다음 점이 토출 구간
      o.seg = o.bond ? Math.hypot(b.p[0] - o.p[0], b.p[1] - o.p[1], b.p[2] - o.p[2]) : 0;
      bondLen += o.seg;
      if (o.d) labels[o.l] = 1;
    });
    return { pts: pts, bondLen: bondLen, nLabels: Object.keys(labels).length, svg: svg };
  }
  function rpLoad(result, part) {
    var key = result + '|' + part;
    if (RP.key === key) return;
    RP.key = key; RP.data = null; RP.loading = true; RP.idx = 0;
    fetch('/out/' + encodeURIComponent(result) + '/path' + part + '_corrected.csv').then(function (r) { if (!r.ok) throw new Error(r.status); return r.text(); })
      .then(function (txt) { if (RP.key === key) RP.data = rpParse(txt); })
      .catch(function () { if (RP.key === key) RP.data = false; })
      .then(function () { RP.loading = false; });
  }
  function rpNearest(D, p) {                            // 로봇 위치에서 가장 가까운 경로 점 (앞으로만 → 벗어나면 전체)
    var pts = D.pts, n = pts.length;
    var near = function (lo, hi) {
      var bi = -1, bd = Infinity;
      for (var i = Math.max(0, lo); i <= Math.min(n - 1, hi); i++) {
        var q = pts[i].p, dd = (q[0] - p[0]) * (q[0] - p[0]) + (q[1] - p[1]) * (q[1] - p[1]) + (q[2] - p[2]) * (q[2] - p[2]);
        if (dd < bd) { bd = dd; bi = i; }
      }
      return [bi, Math.sqrt(bd)];
    };
    var r = near(RP.idx - 2, RP.idx + 150);
    if (r[1] > 4) { var g = near(0, n - 1); if (g[1] < r[1]) r = g; }
    RP.idx = r[0];
    return r;
  }
  function rpDraw(D, upto, tail) {                      // → {rest: 전체 토출 경로, done: upto 점까지 (+ 로봇 위치까지 한 줄), travel: 접근·이탈·이동}
    var f = function (s) { return s[0].toFixed(2) + ' ' + s[1].toFixed(2); };
    var rest = '', done = '', travel = '', doneLen = 0, pts = D.pts;
    for (var i = 0; i < pts.length - 1; i++) {
      var a = pts[i], b = pts[i + 1];
      if (a.bond) {
        var startRun = i === 0 || !pts[i - 1].bond;
        rest += (startRun ? 'M' + f(a.s) : '') + ' L' + f(b.s);
        if (i < upto) { done += (startRun || done === '' ? 'M' + f(a.s) : '') + ' L' + f(b.s); doneLen += a.seg; }
      } else {
        travel += 'M' + f(a.s) + ' L' + f(b.s);
      }
    }
    if (tail && upto >= 0 && upto < pts.length && pts[upto].bond) done += (done ? '' : 'M' + f(pts[upto].s)) + ' L' + f(tail);
    return { rest: rest, done: done, travel: travel, doneLen: doneLen };
  }
  // StageView 값(v)을 실제 경로로 — 작업자 화면 실데이터 · 지금 연속 작업의 부품을 본딩 중(또는 끝)일 때
  function realPathVals(props, v) {
    var A = L && L.job && L.job.auto;
    var mode = props.mode;
    if (!A || !A.result || !A.part || (mode !== 'bond' && mode !== 'done') || props.part !== A.part_id) return;
    rpLoad(A.result, A.part);
    rpModel();
    if (mode === 'bond') { RP.wantAt = Date.now(); rpPoll(); }
    var D = RP.data;
    if (!D) return;
    var live = mode === 'bond' && RP.tcp && Date.now() - RP.tcpAt < 2000;
    var near = live ? rpNearest(D, RP.tcp) : null;
    var tcpS = live ? D.svg(RP.tcp) : null;
    var full = mode === 'done' || /완료/.test((v.d && v.d.mode) || '');
    var dr = rpDraw(D, full ? D.pts.length : near ? near[0] : -1, near && near[1] < 3 ? tcpS : null);
    var dot = tcpS ? 'M' + tcpS[0].toFixed(2) + ' ' + tcpS[1].toFixed(2) + 'h0.01' : '';
    var first = D.pts.filter(function (o) { return o.bond; })[0];
    var d = v.d;
    if (d) {
      // 크게 보기 틀(viewBox)은 CAD 부품 둘레 기준이라 실제 경로 끝이 잘릴 수 있다 → 실제 경로 둘레(+4 mm)까지 넓힌다
      var vb = String(d.vb || '').split(' ').map(Number);
      if (vb.length === 4 && vb.every(isFinite)) {
        var x0 = vb[0], y0 = vb[1], x1 = vb[0] + vb[2], y1 = vb[1] + vb[3];
        D.pts.forEach(function (o) { x0 = Math.min(x0, o.s[0] - 4); y0 = Math.min(y0, o.s[1] - 4); x1 = Math.max(x1, o.s[0] + 4); y1 = Math.max(y1, o.s[1] + 4); });
        var hh = y1 - y0;                               // 위 이름표 · 아래 범례 칸에 그림 끝(로봇 점)이 가리지 않게 위아래 여유
        y0 -= hh * 0.12; y1 += hh * 0.14;
        d.vb = [x0, y0, x1 - x0, y1 - y0].map(function (n) { return n.toFixed(2); }).join(' ');
      }
      d.rest = full ? '' : dr.rest; d.done = full ? dr.rest : dr.done; d.travel = dr.travel; d.preview = '';
      d.dotD = full ? '' : dot;
      d.startD = first ? 'M' + first.s[0].toFixed(2) + ' ' + first.s[1].toFixed(2) + 'h0.01' : '';
      if (!full) d.mode = '본딩 중 ' + Math.round(100 * Math.min(1, dr.doneLen / Math.max(1e-6, D.bondLen))) + '%';
      d.sub = '실제 경로 (보정 · 승인본) ' + D.bondLen.toFixed(1) + ' mm · ' + D.nLabels + '구간' + (full ? '' : live ? ' · 로봇 위치 실시간' : ' · 로봇 위치 기다리는 중');
    }
    (v.ov || []).forEach(function (o) {
      if (o.id !== A.part_id) return;
      o.rest = full ? '' : dr.rest; o.path = full ? dr.rest : dr.done; o.travel = dr.travel; o.dotD = full ? '' : dot;
    });
  }
  function installStage(Comp) {
    var P = Comp.prototype;
    partIcons(Comp);                                     // 본딩 순서 블록의 부품 그림 (CAD 외곽선)
    var rv = P.renderVals;
    P.renderVals = function () {
      var v = stpDeep(rv.call(this), 0);
      (v && v.ov || []).forEach(function (o) { o.name = wrapUnderscore(o.name); });
      // 부품 선택(idle)에서 아무것도 안 골랐으면 지그 전체 그림에 강조를 두지 않는다 — dc 는 그때도 첫 부품(Cover_Rear)을
      // «보고 있는 부품»으로 잡아 파란 테두리·옅은 칠을 그렸다 (시연·실데이터 모두)
      var picked = (this.props.sel || []).some(Boolean);
      if (v && this.props.mode === 'idle' && !picked) {
        (v.ov || []).forEach(function (o) { o.ring = 'none'; o.hl = 'transparent'; });
        blankDetail(v);                                  // 오른쪽 크게 보기도 비운다 (dc 는 Cover_Rear 경로 미리보기를 그렸다)
      }
      if (!isLive() || page() !== 'main' || !v || !v.d) return v;
      var d = v.d;
      var mode = this.props.mode;
      var A = L && L.job && L.job.auto;
      d.sub = String(d.sub || '').replace(/ · 예상 [\d.]+초/, '');
      if (mode === 'scan') d.sub = /완료/.test(d.mode) ? '촬영 완료 · 정합에 쓰여요' : '3D 촬영 중 · ' + ((L && L.camera && L.camera.model) || '3D 카메라');
      else if (mode === 'align' && d.mode === '정합 완료') d.sub = '보정 완료' + (A && A.move_max != null ? ' · 최대 이동 ' + Number(A.move_max).toFixed(2) + ' mm' : '');
      else if (mode === 'align' && /정합 중|정합 대기/.test(d.mode)) d.sub = '촬영 데이터로 정합 · 경로 보정 중' + (A && A.mode ? ' (' + modeOfRun(A.mode) + ')' : '');
      else if (mode === 'align' && d.mode === '정합 실패') d.sub = (A && A.msg) || '정합에 실패했어요';
      else if (mode === 'verify') {
        d.hasSteps = false;
        d.hasVAlert = false;
        d.vOk = (d.vOk || '') + (d.vWarn || '') + (d.vBad || '');
        d.vWarn = '';
        d.vBad = '';
        d.mode = /통과|실패/.test(d.mode) ? '검증 통과' : '검증 중';
        d.sub = d.mode === '검증 통과' ? 'MoveIt 계획 · 실행 전 검사 통과' : 'MoveIt 계획 · 실행 전 검사 중';
      }
      try { realPathVals(this.props, v); } catch (e) { if (window.console) console.error('live.js 실제 경로', e); }
      return v;
    };
  }

  // ---------------------------------------------------------------- 화면 아래에 덧붙이는 칸 (dc 파일에 자리가 없는 조작)
  //   장비 상태: 아래 덧붙이는 칸 없음 — FR5 활성화(복구) · 홈 복귀, 카메라 대기 모드는 카드 안 «장비 제어»에 (statusCtl · statusSlots)
  //   개발자 모드: 고급 정합 설정 (작업 시작 때 넘기는 반경 · 허용값 · 한계 · 배율 고정 · 자세 불확실도) + «상세 화면» 카드 (js/detail.js)
  //   (작업자 화면의 «자세히 보기» 링크 줄은 2026-11-05 사용자 요청으로 뺌 — 같은 것이 개발자 모드 «상세 화면» 카드에 있다)
  var extraEl = null;
  var extraMsg = { text: '', tone: 'ok', until: 0 };
  // k: 알림을 보일 칸 (장비 상태 카드 안의 조작 칸 'camera' · 'robot' — 없으면 아래 덧붙인 칸)
  function extraSay(text, tone, k) { extraMsg = { text: text, tone: tone || 'ok', until: Date.now() + 7000, k: k }; extraRender(); }
  var X = {
    card: 'margin:0 32px 28px;padding:22px 24px;border-radius:20px;background:#FFFFFF;border:1px solid #E2E7EE;color:#121722;',
    h: 'margin:0;font-size:18px;font-weight:700;',
    sub: 'font-size:13px;color:#5B6573;',
    sec: 'display:flex;flex-direction:column;gap:10px;padding:16px 0;border-top:1px solid #EEF1F5;',
    row: 'display:flex;flex-wrap:wrap;align-items:center;gap:10px;',
    k: 'font-size:15px;font-weight:700;min-width:120px;',
    note: 'font-size:13px;color:#5B6573;line-height:1.5;',
    link: 'display:inline-flex;align-items:center;height:40px;padding:0 14px;border-radius:10px;border:1px solid #D5DBE3;background:#FFFFFF;color:#1748A8;font-size:14px;font-weight:600;text-decoration:none;',
  };
  function xbtn(h, label, onClick, kind, off, title, extra) {
    var st = off ? 'background:#EEF1F5;color:#6B7585;border:1px solid #E2E7EE;cursor:not-allowed;'
      : kind === 'primary' ? 'background:#1F5FD6;color:#FFFFFF;border:1px solid #1F5FD6;cursor:pointer;'
      : kind === 'danger' ? 'background:#FFFFFF;color:#B42318;border:1.5px solid #E3A8A3;cursor:pointer;'
      : 'background:#FFFFFF;color:#121722;border:1.5px solid #C9D1DB;cursor:pointer;';
    return h('button', { type: 'button', disabled: !!off, title: title || '', onClick: off ? null : onClick, style: 'height:44px;padding:0 18px;border-radius:12px;font-size:15px;font-weight:700;font-family:inherit;' + st + (extra || '') }, label);
  }
  // full: 칸 폭을 꽉 채우고 버튼을 같은 폭으로 (장비 상태 카드 안)
  function xseg(h, list, cur, pick, off, full) {
    return h('div', { role: 'group', style: (full ? 'display:flex;' : 'display:inline-flex;') + 'gap:4px;padding:4px;border-radius:12px;background:#EEF1F5;' }, list.map(function (o) {
      var on = o.id === cur;
      return h('button', { type: 'button', 'aria-pressed': on, disabled: !!off, onClick: off || on ? null : function () { pick(o.id); },
        style: (full ? 'flex:1;' : '') + 'height:38px;padding:0 14px;border:none;border-radius:9px;font-family:inherit;font-size:14px;cursor:' + (off ? 'not-allowed' : 'pointer') + ';font-weight:' + (on ? 700 : 500) + ';background:' + (on ? '#FFFFFF' : 'transparent') + ';color:' + (on ? '#1748A8' : '#4A5565') + ';box-shadow:' + (on ? '0 1px 2px rgba(16,24,40,.14)' : 'none') }, o.t);
    }));
  }
  function xmsg(h, k) {
    if (!extraMsg.text || Date.now() > extraMsg.until || extraMsg.k !== k) return null;
    var c = extraMsg.tone === 'bad' ? ['#FDECEA', '#B42318'] : ['#E5F4EC', '#0A6A4A'];
    return h('div', { role: 'status', style: 'margin-top:4px;padding:10px 14px;border-radius:10px;font-size:14px;background:' + c[0] + ';color:' + c[1] }, extraMsg.text);
  }
  function busyNow() {
    var C = (L && L.ctl) || {};
    return (C.job && C.job.state === 'running') || (C.purge && (C.purge.state === 'starting' || C.purge.state === 'on')) || (C.test && C.test.state === 'running') ||
      (L && L.job && L.job.auto && L.job.auto.state === 'running');
  }

  // 장비 상태: 로봇팔(활성화 · 홈 복귀) · 카메라(대기 모드) 조작은 dc 카드의 «장비 제어» 칸 안에 넣는다 (2026-11-05 사용자 요청 — 예전엔 아래 «장비 조작» 칸).
  // dc 칸(제목 · 다시 시작 버튼 · 설명)의 맨 끝에 덧붙이고(Preact 가 dc 쪽 노드 순서를 건드리지 않게) CSS order 로 [제목 → 조작 → 다시 시작 · 재부팅 → 설명]
  function statusCtl(h, k) {
    var f = (L && L.fr5) || {};
    var cam = (L && L.camera) || {};
    if (k === 'robot') {
      var homeing = f.job && f.job.stage === 'home';
      var man = robotManual();
      var rsAct = restartActive('robot');
      var homeBlock = !fresh() ? '실데이터가 끊겨 있어요' : man ? '수동 조작 중이에요' : busyNow() ? '작업 · 토출 중이에요' : (f.block || []).join(' · ');
      // [활성화 (복구)] 버튼은 2026-11-06 사용자 요청으로 뺌 — 같은 복구(fr5 enable)는 작업자 화면 [로봇 상태 다시 확인]에 남아 있다
      // 조작 모드: 자동(기본) · 수동(드라이버 끔). 바꾸기 전에 확인 창 (dc 의 확인 창을 그대로 — statusVals 의 RM)
      var modeBlock = !fresh() ? '실데이터가 끊겨 있어요' : rsAct ? '' : restartBlock('robot');
      var pickMode = function (m) {
        if (!statusComp) return;
        if (modeBlock) return extraSay('조작 모드를 바꿀 수 없어요 · ' + modeBlock, 'bad', 'robot');
        statusComp.setState({ dlg: m === 'manual' ? 'rm-manual' : 'rm-auto', safe: false });
      };
      var modeCur = rsAct && L.ctl.restart.robot.kind === 'manual' ? 'manual' : rsAct && L.ctl.restart.robot.kind === 'auto' ? 'auto' : man ? 'manual' : 'auto';
      var modeBox = h('div', { style: 'display:flex;flex-direction:column;gap:8px;' }, [
        h('span', { style: 'font-size:13px;font-weight:600;color:#4A5565;' }, '조작 모드'),
        xseg(h, [{ id: 'auto', t: '자동 조작' }, { id: 'manual', t: '수동 조작' }], modeCur, pickMode, !fresh() || rsAct, true),
        h('div', { style: X.note }, rsAct && (L.ctl.restart.robot.kind === 'manual' || L.ctl.restart.robot.kind === 'auto') ? L.ctl.restart.robot.msg
          : man ? '수동 조작 중 · 로봇 드라이버를 꺼 두었어요. 작업하려면 «자동 조작»으로 바꿔 주세요.'
          : '기본은 자동 조작이에요. 수동 조작으로 바꾸면 로봇 드라이버를 꺼서 티치 펜던트 · FR5 화면으로 움직일 수 있어요.'),
      ]);
      var doHome = function () {
        if (!window.confirm('로봇을 홈(init_set 자세)으로 보낼까요?\n\n로봇이 움직여요 (MoveIt 계획 · 충돌 검사).' + SAFETY)) return;
        post('fr5', { action: 'home' }).then(function () { extraSay('홈 복귀를 시작했어요', 'ok', 'robot'); }).catch(function (e) { extraSay('홈 복귀를 시작하지 못했어요 · ' + e.message, 'bad', 'robot'); });
      };
      return h('div', { style: 'display:flex;flex-direction:column;gap:8px;' }, [
        modeBox,
        h('div', { style: 'display:flex;gap:8px;margin-top:4px;' }, [
          xbtn(h, homeing ? '홈 복귀 중…' : '홈 복귀', doHome, 'primary', !!homeBlock || homeing, homeBlock || '저장된 init_set 자세로 이동', 'flex:1;height:48px;padding:0 10px;'),
        ]),
        homeBlock && !homeing && !man ? h('div', { style: X.note }, '홈 복귀를 할 수 없어요 · ' + homeBlock) : null,
        xmsg(h, 'robot'),
      ]);
    }
    var setMode = function (m) {
      post('camera-mode', { mode: m }).then(function () { extraSay('카메라 대기 모드를 바꿨어요 · ' + { proj: '투사광 대기', warm: '예열 유지', off: '쉼' }[m], 'ok', 'camera'); })
        .catch(function (e) { extraSay('카메라 대기 모드를 못 바꿨어요 · ' + e.message, 'bad', 'camera'); });
    };
    return h('div', { style: 'display:flex;flex-direction:column;gap:8px;' }, [
      h('span', { style: 'font-size:13px;font-weight:600;color:#4A5565;' }, '대기 모드'),
      xseg(h, [{ id: 'proj', t: '투사광 대기' }, { id: 'warm', t: '예열 유지' }, { id: 'off', t: '쉼' }], cam.standby, setMode, !fresh() || cam.busy, true),
      h('div', { style: X.note }, '기본은 투사광 대기예요. 바꾸면 온도가 자리 잡는 데 10분 넘게 걸려요. 로봇이 움직이는 동안은 모드와 상관없이 투사광이에요.'),
      xmsg(h, 'camera'),
    ]);
  }
  var STATUS_SLOTS = [['camera', '카메라 상태'], ['robot', '로봇팔 상태']];
  var ST_BOX = '#app section[aria-label$=" 상태"] > div:last-child';      // dc 카드의 «장비 제어» 칸 (윗줄이 구분선)
  function statusSlots(P) {
    if (!document.getElementById('live-status-style')) {
      var css = document.createElement('style');
      css.id = 'live-status-style';
      css.textContent =
        'body.live-status ' + ST_BOX + ' > h3 { order: 0; }\n' +
        'body.live-status ' + ST_BOX + ' > .live-slot { order: 1; }\n' +
        // 다시 시작 · 재부팅은 칸 맨 아래 (칸 높이를 세 카드가 같게 맞추니 버튼 줄도 같은 높이)
        'body.live-status ' + ST_BOX + ' > button { order: 2; margin-top: auto; }\n' +
        'body.live-status ' + ST_BOX + ' > p { order: 3; }\n';
      document.head.appendChild(css);
    }
    STATUS_SLOTS.forEach(function (c) {
      var box = document.querySelector('#app section[aria-label="' + c[1] + '"] > div:last-child');
      if (!box) return;
      // 카드에 진행 막대(다시 시작 · 조작 모드 바꾸기 · 예열)가 생기거나 없어지면 Preact 가 예전 «장비 제어» 칸 div 를 다른 칸으로 다시 써서
      // 거기 붙여 둔 조작 칸이 남는다 (2026-11-06 — 조작 칸이 두 번 보임) → 지금 칸 밖의 것은 내리고 뗀다
      Array.prototype.forEach.call(box.parentNode.querySelectorAll('.live-slot'), function (el) {
        if (el.parentNode === box) return;
        try { P.render(null, el); } catch (e) { /* 이미 내려감 */ }
        el.remove();
      });
      var slot = box.querySelector(':scope > .live-slot');
      if (!slot) { slot = document.createElement('div'); slot.className = 'live-slot'; box.appendChild(slot); }
      try { P.render(statusCtl(P.h, c[0]), slot); } catch (e) { if (window.console) console.error('live.js status slot', e); }
    });
    alignStatusCards();
  }
  // 세 카드의 «장비 제어» 구분선 · 다시 시작 버튼 줄을 맞춘다: 같은 줄에 놓인 카드끼리 설명 높이 → 칸 높이를 가장 큰 것에 맞춤
  // (칸은 카드 아래에 붙어 있어서 높이가 같으면 윗줄 구분선도 같은 높이)
  function alignStatusCards() {
    var boxes = Array.prototype.slice.call(document.querySelectorAll(ST_BOX));
    var notes = boxes.map(function (b) { return b.querySelector(':scope > p'); });
    boxes.forEach(function (b, i) { b.style.minHeight = ''; b.style.paddingBottom = ''; if (notes[i]) notes[i].style.minHeight = ''; });
    var rows = {};
    boxes.forEach(function (b, i) { var t = Math.round(b.parentNode.getBoundingClientRect().top); (rows[t] = rows[t] || []).push(i); });
    Object.keys(rows).forEach(function (t) {
      var ix = rows[t];
      if (ix.length < 2) return;
      var nh = Math.max.apply(null, ix.map(function (i) { return notes[i] ? notes[i].offsetHeight : 0; }));
      ix.forEach(function (i) { if (notes[i]) notes[i].style.minHeight = nh + 'px'; else if (nh) boxes[i].style.paddingBottom = (nh + 10) + 'px'; });
      var bh = Math.max.apply(null, ix.map(function (i) { return boxes[i].offsetHeight; }));
      ix.forEach(function (i) { boxes[i].style.boxSizing = 'border-box'; boxes[i].style.minHeight = bh + 'px'; });
    });
  }

  // 개발자 모드 = «상세 화면» 카드 (정합 결과 3D · 촬영 PCD · 토출 기록 — js/detail.js, 2026-11-05. 없거나 오류면 카드 없이)
  // «고급 정합 설정» 칸(반경 · 허용값 · 한계 · 배율 고정 · 자세 불확실도)은 2026-11-06 사용자 «정합 탭은 3D 정합 결과와 로그만» 으로 뺐다 —
  // 값은 작업 설정 파일(bonding_settings.json)에 남은 그대로 정합에 넘어간다 (ctl.py job_body).
  // 예전 오차보정 화면 링크 칸은 11-05 사용자 요청으로 뺐고 옛 상세 화면(ec)도 지움 — 토출 기록 내려받기 · FR5 관절 3D 는 이 카드(detail.js) 안에
  // 개발자 모드 탭 → 아래에 붙일 상세 화면 (2026-11-05 사용자 «상세 화면이 모든 탭에 뜬다 — 재배치»)
  //   카메라 = 촬영 PCD · 정합 = 정합 결과 3D (아래가 아니라 탭 줄 바로 밑 — alignSlot) · 검증 = 정합 결과 3D(보정 경로) · 본딩 = FR5 관절 3D · 토출 기록 · 로그 = 토출 기록
  //   PC · 네트워크, 작업자 설정 = 없음
  //   (11-05 저녁 사용자 «본딩에서는 상세 화면을 빼고, 로봇팔 현재 상태 탭에 FR5 관절각 화면») → 본딩 = 없음, 로봇팔(live.js 가 더한 탭) = FR5 관절 3D
  var DBG_DETAIL = { camera: ['scan'], align: ['res'], post: ['res'], robot: ['fr5'], logs: ['run'] };

  // ---------------------------------------------------------------- 개발자 모드 «카메라» 탭: 현재 상태 촬영 · 2D 촬영 설정 시험 (2026-11-05 사용자)
  //   [3D + 2D 촬영] = 작업과 같은 촬영(저장된 3D · 2D 설정)으로 지그 전체를 찍어 2D 사진을 보이고 3D 는 아래 «촬영 PCD» 카드에 연다.
  //   로봇은 안 움직인다. 파일은 스캔 폴더 check/ (최근 20벌만 — ctl.py prune_check).
  //   2D 설정: 바로 노출 시간 · 조리개 · 밝기 · 게인을 바꿔 [2D 시험 촬영] (임시 설정 파일로, 저장된 설정은 그대로) → [이 값으로 저장] =
  //   작업 촬영 때 같이 찍는 2D 사진의 설정 파일(zivid_2d_settings.yml)에 (서버가 예전 파일을 backup_2d/ 에 남김).
  var S2D = [
    { k: 'exposure', t: '노출 시간', min: 900, max: 40000, nmax: 100000, step: 1, tip: '길수록 밝아요 · 8333 µs(1/120초)의 배수면 형광등 깜빡임이 덜 보여요',
      fmt: function (v) { return Math.round(v) + ' µs'; } },
    { k: 'aperture', t: '조리개', min: 1.4, max: 32, step: 0.1, tip: '숫자가 클수록 어두워지고 초점이 깊어져요', fmt: function (v) { return 'f/' + (+v).toFixed(1); } },
    { k: 'brightness', t: '밝기 (조명)', min: 0, max: 2.5, step: 0.05, tip: '카메라 조명 세기 · 0 이면 조명 없이', fmt: function (v) { return (+v).toFixed(2); } },
    { k: 'gain', t: '게인', min: 1, max: 16, step: 0.1, tip: '올리면 밝아지지만 잡음이 늘어요', fmt: function (v) { return (+v).toFixed(1); } },
  ];
  var s2dDraft = null;          // 바로 바꾸는 중인 값 (저장 전)
  var camShown = null;          // 3D 를 자동으로 연 현재 상태 촬영 id (처음 본 것은 안 엶 — 새로 찍은 것만)
  var camPend = 0;              // 요청을 보낸 뒤 다음 상태가 올 때까지 버튼 잠금
  var imgStat = {};             // 2D 사진 주소 → {mean, hi, lo} (평균 밝기 · 하얗게 날아간 · 까맣게 묻힌 비율)
  function imgStats(url) {
    if (imgStat[url]) return imgStat[url];
    imgStat[url] = { busy: true };
    var im = new Image();
    im.onload = function () {
      try {
        var w = Math.min(640, im.naturalWidth), hh = Math.max(1, Math.round(im.naturalHeight * w / im.naturalWidth));
        var cv = document.createElement('canvas');
        cv.width = w; cv.height = hh;
        var g = cv.getContext('2d');
        g.drawImage(im, 0, 0, w, hh);
        var d = g.getImageData(0, 0, w, hh).data, n = w * hh, sum = 0, hi = 0, lo = 0;
        for (var i = 0; i < d.length; i += 4) {
          var mx = Math.max(d[i], d[i + 1], d[i + 2]);
          sum += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
          if (mx >= 250) hi++;
          if (mx <= 6) lo++;
        }
        imgStat[url] = { mean: sum / n, hi: hi / n, lo: lo / n, w: im.naturalWidth, h: im.naturalHeight };
      } catch (e) { imgStat[url] = { err: e.message }; }
      extraRender();
    };
    im.onerror = function () { imgStat[url] = { err: '사진을 못 불러왔어요' }; extraRender(); };
    im.src = url;
    return imgStat[url];
  }
  function camBlock() {
    if (!fresh()) return '실데이터가 끊겨 있어요';
    var C = L.ctl || {}, K = C.cam || {}, J = L.job || {}, f = L.fr5 || {};
    if ((K.check && K.check.state === 'running') || (K.test2d && K.test2d.state === 'running') || Date.now() < camPend) return '촬영 중이에요';
    if (C.job && C.job.state === 'running') return '본딩 작업 중이에요 (' + C.job.id + ')';
    if (J.auto && J.auto.state === 'running') return '작업이 진행 중이에요 (' + J.auto.name + ')';
    if (J.busy) return '장비 작업 중이에요 (' + J.busy.name + ')';
    if (f.job) return '로봇 작업 중이에요 (' + f.job.name + ')';
    if (L.camera && L.camera.busy) return '카메라가 다른 요청을 하는 중이에요';
    var R = C.restart && C.restart.camera;
    if (R && /^(stopping|starting|waiting)$/.test(R.phase)) return '카메라 드라이버를 다시 시작하는 중이에요';
    return '';
  }
  function s2dDesc(p) { return S2D.map(function (s) { return s.t + ' ' + s.fmt(p[s.k]); }).join(' · '); }
  function camCheck(comp) {
    var b = camBlock();
    if (b) { extraSay('촬영할 수 없어요 · ' + b, 'bad', 'cam'); if (comp) toast(comp, '촬영할 수 없어요 · ' + b, 6000); return; }
    camPend = Date.now() + 4000;
    post('cam-check').then(function () {
      extraSay('지그 전체를 3D + 2D 로 찍는 중이에요 · 15초쯤 걸려요', 'ok', 'cam');
      if (comp) toast(comp, '실제 카메라로 촬영을 시작했어요 · 아래 «현재 상태 촬영»에 나와요', 5000);
    }).catch(function (e) {
      camPend = 0;
      extraSay('촬영하지 못했어요 · ' + e.message, 'bad', 'cam');
      if (comp) toast(comp, '촬영하지 못했어요 · ' + e.message, 8000);
    });
  }
  function camImg(h, title, path, ts, sub, empty) {
    var box = 'border-radius:12px;border:1px solid #E2E7EE;background:#F7F9FC;';
    if (!path) return h('figure', { style: 'margin:0;display:flex;flex-direction:column;gap:6px;min-width:0;' }, [
      h('div', { style: 'font-size:15px;font-weight:700;' }, title),
      h('div', { style: box + 'display:flex;align-items:center;justify-content:center;min-height:220px;padding:16px;text-align:center;font-size:14px;color:#5B6573;' }, empty)]);
    var url = '/api/image2d?f=' + encodeURIComponent(path) + '&t=' + Math.round(ts || 0);
    var st = imgStats(url);
    var pc = function (x) { return (x * 100).toFixed(x < 0.01 ? 2 : 1) + '%'; };
    return h('figure', { style: 'margin:0;display:flex;flex-direction:column;gap:6px;min-width:0;' }, [
      h('div', { style: 'font-size:15px;font-weight:700;' }, title),
      h('a', { href: url, target: '_blank', rel: 'noopener', title: '원본 크기로 보기 (새 탭)' },
        h('img', { src: url, alt: title, style: box + 'display:block;width:100%;height:auto;background:#0B0F17;' })),
      h('figcaption', { style: X.note }, [sub,
        st && st.mean != null ? h('div', { style: 'font-variant-numeric:tabular-nums;' }, '평균 밝기 ' + Math.round(st.mean) + ' / 255 · 하얗게 날아감 ' + pc(st.hi) + ' · 까맣게 묻힘 ' + pc(st.lo)) : null]),
    ]);
  }
  function camCard(h) {
    var C = L && L.ctl, K = C && C.cam;
    var card = function (kids) { return h('section', { style: X.card, 'aria-label': '현재 상태 촬영', id: 'live-camcheck' }, kids); };
    var head = function (sub) {
      return h('div', { style: 'display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:8px;margin-bottom:6px;' }, [
        h('h2', { style: X.h }, '현재 상태 촬영 (실장비)'), h('span', { style: X.sub }, sub)]);
    };
    if (!K) return card([head(''), h('div', { style: X.note }, '대시보드 서버가 아직 이 기능이 없는 버전이에요 — 서버(serve.py)를 다시 띄우면 켜져요.')]);
    var CK = K.check, T = K.test2d, SV = K.s2d || {};
    var block = camBlock();
    var now = Date.now();
    var secs = function (x) { return Math.max(0, Math.round((now - toClient(x.started)) / 1000)) + '초'; };
    // 새로 찍은 현재 상태 → 아래 «촬영 PCD» 카드에 3D 를 연다 (한 번만)
    if (camShown === null) camShown = CK ? CK.id : '';
    var open3d = function () {
      if (!(CK && CK.pcd && window.LiveDetail && window.LiveDetail.showPcd)) return;
      window.LiveDetail.showPcd(CK.pcd, '현재 상태 ' + hms(toClient(CK.ended || CK.started)));
      setTimeout(function () { var el = document.querySelector('#live-extra section[aria-label="상세 화면"]'); if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' }); }, 80);
    };
    if (CK && CK.state === 'done' && CK.id !== camShown) { camShown = CK.id; setTimeout(function () { if (window.LiveDetail && window.LiveDetail.showPcd) window.LiveDetail.showPcd(CK.pcd, '현재 상태 ' + hms(toClient(CK.ended))); }, 0); }
    var ckRun = CK && CK.state === 'running', tRun = T && T.state === 'running';
    var ckLine = ckRun ? '3D + 2D 촬영 중 · ' + secs(CK) + ' (보통 15초 안팎)'
      : CK ? (CK.state === 'done' ? '마지막 ' + mdhms(toClient(CK.ended)) + ' · ' + CK.msg : '실패 ' + mdhms(toClient(CK.ended)) + ' · ' + CK.msg + (CK.tail && CK.tail.length ? ' · ' + String(CK.tail[CK.tail.length - 1]).slice(0, 90) : ''))
      : '아직 찍지 않았어요';
    // 2D 설정 바
    var D = s2dDraft || {};
    S2D.forEach(function (s) { if (D[s.k] == null) D[s.k] = SV[s.k] != null ? SV[s.k] : s.min; });
    var lockEdit = tRun || !!SV.error;
    var edit = function (k, v) { s2dDraft = Object.assign({}, D); s2dDraft[k] = v; extraRender(); };
    var vals = function () { var p = {}; S2D.forEach(function (s) { p[s.k] = Number(D[s.k]); }); return p; };
    var bad = S2D.filter(function (s) { var x = Number(D[s.k]); return !isFinite(x) || x < s.min || x > (s.nmax || s.max); }).map(function (s) { return s.t; });
    var same = function (a, b) { return !!a && !!b && S2D.every(function (s) { return Math.abs(Number(a[s.k]) - Number(b[s.k])) < 1e-9; }); };
    var changed = !same(vals(), SV);
    var tested = T && T.state === 'done' && same(vals(), T.vals);
    var slider = function (s) {
      var v = D[s.k], sv = SV[s.k];
      return h('div', { title: s.tip, style: 'display:grid;grid-template-columns:minmax(96px,120px) minmax(0,1fr) 112px;align-items:center;gap:8px 14px;' }, [
        h('div', null, [h('div', { style: 'font-size:15px;font-weight:700;' }, s.t),
          h('div', { style: 'font-size:12px;color:#5B6573;' }, '저장 ' + (sv == null ? '—' : s.fmt(sv)))]),
        h('input', { type: 'range', min: s.min, max: s.max, step: s.step, value: Math.min(s.max, Number(v) || s.min), disabled: lockEdit, 'aria-label': s.t,
          onInput: function (e) { edit(s.k, e.target.value); }, style: 'width:100%;height:32px;accent-color:#1F5FD6;cursor:' + (lockEdit ? 'not-allowed' : 'pointer') + ';' }),
        h('input', { type: 'number', min: s.min, max: s.nmax || s.max, step: s.step, value: v, disabled: lockEdit, 'aria-label': s.t + ' 값',
          onInput: function (e) { edit(s.k, e.target.value); },
          style: 'width:100%;height:40px;padding:0 10px;border-radius:10px;border:1.5px solid #C3CCD7;font-size:15px;font-family:inherit;font-variant-numeric:tabular-nums;box-sizing:border-box;' }),
      ]);
    };
    var expQuick = h('div', { style: 'display:flex;flex-wrap:wrap;align-items:center;gap:6px;font-size:13px;color:#5B6573;padding-left:2px;' }, ['깜빡임이 덜한 노출:'].concat(
      [8333, 16667, 25000, 33333].map(function (x) {
        return h('button', { type: 'button', disabled: lockEdit, onClick: function () { edit('exposure', x); },
          style: 'height:30px;padding:0 10px;border-radius:8px;border:1px solid #D5DBE3;background:' + (Number(D.exposure) === x ? '#EAF1FE' : '#FFFFFF') + ';color:#1748A8;font-size:13px;font-family:inherit;cursor:pointer;' }, x + ' µs');
      })));
    var doTest = function () {
      if (bad.length) return extraSay('값을 확인해 주세요 · ' + bad.join(', '), 'bad', 'cam');
      var b = camBlock();
      if (b) return extraSay('촬영할 수 없어요 · ' + b, 'bad', 'cam');
      camPend = Date.now() + 4000;
      post('cam-2d', vals()).then(function () { extraSay('2D 시험 촬영 중이에요 · 몇 초 걸려요', 'ok', 'cam'); })
        .catch(function (e) { camPend = 0; extraSay('2D 시험 촬영을 못 했어요 · ' + e.message, 'bad', 'cam'); });
    };
    var doSave = function () {
      if (bad.length) return extraSay('값을 확인해 주세요 · ' + bad.join(', '), 'bad', 'cam');
      if (!window.confirm('이 값으로 2D 촬영 설정을 저장할까요?\n\n' + s2dDesc(vals()) + '\n(지금 저장된 값: ' + s2dDesc(SV) + ')\n\n' +
        (tested ? '' : '※ 이 값으로는 아직 시험 촬영을 하지 않았어요.\n\n') + '다음 작업부터 촬영 때 같이 찍는 2D 사진이 이 설정으로 찍혀요. 예전 설정 파일은 backup_2d 폴더에 남겨요.')) return;
      post('cam-2d-save', vals()).then(function (r) {
        s2dDraft = null;
        if (L && L.ctl && r) L.ctl.cam = r;
        extraSay('2D 촬영 설정을 저장했어요 · 다음 촬영부터 써요', 'ok', 'cam');
      }).catch(function (e) { extraSay('저장하지 못했어요 · ' + e.message, 'bad', 'cam'); });
    };
    var tLine = tRun ? '2D 시험 촬영 중 · ' + secs(T)
      : T ? (T.state === 'done' ? '시험 ' + hms(toClient(T.ended)) + ' · ' + s2dDesc(T.vals) : '시험 실패 · ' + T.msg + (T.tail && T.tail.length ? ' · ' + String(T.tail[T.tail.length - 1]).slice(0, 90) : ''))
      : '';
    return card([
      head('지그 전체를 작업과 같은 설정으로 찍어 지금 상태를 봐요 · 로봇은 안 움직여요'),
      h('div', { style: X.sec }, [
        h('div', { style: X.row }, [
          xbtn(h, ckRun ? '촬영 중…' : '3D + 2D 촬영', function () { camCheck(null); }, 'primary', !!block || ckRun, block || '저장된 3D · 2D 설정으로 한 번 찍어요'),
          xbtn(h, '3D 보기', open3d, 'secondary', !(CK && CK.state === 'done'), '아래 «촬영 PCD» 카드에 이번 촬영 점군을 열어요'),
          h('span', { style: 'font-size:14px;color:#4A5565;font-variant-numeric:tabular-nums;' }, ckLine),
        ]),
        block && !ckRun && !tRun ? h('div', { style: X.note }, '지금은 촬영할 수 없어요 · ' + block) : null,
        h('div', { style: 'display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px;' }, [
          camImg(h, '현재 상태 · 2D (저장된 설정)', CK && CK.img, CK && CK.ended, CK && CK.img ? mdhms(toClient(CK.ended)) : '', ckRun ? '찍는 중이에요…' : '[3D + 2D 촬영]을 누르면 여기에 2D 사진이 나와요 · 3D 는 아래 «촬영 PCD» 카드에'),
          camImg(h, '2D 시험 촬영', T && T.img, T && T.ended, T && T.img ? hms(toClient(T.ended)) + ' · ' + s2dDesc(T.vals) : '', tRun ? '찍는 중이에요…' : '아래 바로 값을 바꾼 뒤 [2D 시험 촬영]'),
        ]),
      ]),
      h('div', { style: X.sec }, [
        h('div', { style: 'display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:8px;' }, [
          h('h3', { style: 'margin:0;font-size:16px;font-weight:700;' }, '2D 촬영 설정'),
          h('span', { style: X.sub }, SV.error ? '설정 파일을 못 읽었어요 · ' + SV.error : changed ? (tested ? '시험한 값 · 아직 저장 안 함' : '바꾼 값 · 아직 시험 · 저장 안 함') : '저장된 값')]),
        S2D.map(slider),
        expQuick,
        h('div', { style: X.row }, [
          xbtn(h, tRun ? '시험 촬영 중…' : '2D 시험 촬영', doTest, 'primary', !!block || tRun || bad.length > 0, block || '이 값으로 2D 한 장 (저장된 설정은 그대로)'),
          xbtn(h, '이 값으로 저장', doSave, 'secondary', !changed || tRun || bad.length > 0 || !!(C.job && C.job.state === 'running'), '작업 촬영 때 같이 찍는 2D 사진 설정으로'),
          xbtn(h, '저장된 값으로', function () { s2dDraft = null; extraRender(); }, 'secondary', !changed || tRun),
          tLine ? h('span', { style: 'font-size:14px;color:#4A5565;font-variant-numeric:tabular-nums;' }, tLine) : null,
        ]),
        // 버튼이 잠긴 이유를 버튼 바로 아래에 (2026-11-05 사용자 «[2D 시험 촬영] 안 눌려» — 작업 중이라 잠겼는데 이유가 위 칸에만 있었음)
        block && !tRun ? h('div', { role: 'status', style: 'padding:10px 14px;border-radius:10px;font-size:14px;line-height:1.5;background:#FFF7EA;color:#6B3B00;' },
          '지금은 2D 시험 촬영을 할 수 없어요 · ' + block + '. 끝나면 다시 눌려요 (바는 지금도 움직일 수 있어요).') : null,
        bad.length ? h('div', { style: X.note + 'color:#B42318;' }, '범위를 벗어난 값: ' + bad.join(', ')) : null,
        h('div', { style: X.note }, '2D 사진은 작업 기록 · 리포트에 남는 컬러 사진이에요 (3D 점군 · 정합에는 영향 없음). 시험 촬영은 임시 설정 파일로 찍고, ' +
          '[이 값으로 저장]을 해야 작업 촬영에 써요. 파일: ' + (SV.file || '—')),
        xmsg(h, 'cam'),
      ]),
    ]);
  }
  var dbgTab = null;                                   // 지금 개발자 모드 탭 (Debug renderVals 가 알려 줌)
  var dbgRobot = false;                                // «로봇팔» 탭을 보는 중 (dc 탭이 아니라 live.js 가 탭 줄에 더한 것 — installDebug)
  var dbgLocked = false;                               // 개발자 모드가 잠겨(비밀번호 화면) 있으면 아래 칸도 안 보임
  function debugExtra(h) {
    if (dbgLocked) return null;
    var A = L && L.job && L.job.auto, detail = null;
    var tab = dbgRobot ? 'robot' : dbgTab;
    if (tab === 'align') return null;                     // 정합 탭은 아래에 덧붙이지 않고 탭 줄 밑 칸에 (alignSlot)
    var only = DBG_DETAIL[tab] || null;
    try {
      if (only && window.LiveDetail) detail = window.LiveDetail(h, { X: X, xseg: xseg, xbtn: xbtn, rerender: extraRender, last: (A && A.result) || '', only: only });
    } catch (e) {
      if (window.console) console.error('detail.js', e);
    }
    var cam = null;
    try {
      if (tab === 'camera') cam = camCard(h);              // 카메라 탭: 현재 상태 촬영 · 2D 설정 시험 (그 아래 촬영 PCD 3D)
      else if (tab === 'robot') cam = robotCard(h);        // 로봇팔 탭: 지금 상태 (그 아래 FR5 관절 3D · 관절각)
      else if (tab === 'pc') cam = pinCard(h);             // PC · 네트워크 탭: 개발자 비밀번호 바꾸기
    } catch (e) {
      if (window.console) console.error('live.js 현재 상태 촬영', e);
    }
    if (!detail && !cam) return null;
    return h('div', null, [cam, detail]);
  }

  // ---------------------------------------------------------------- 개발자 모드 «PC · 네트워크» 탭 아래: 개발자 비밀번호 바꾸기 (2026-11-06 사용자 «비밀번호 바꾸는 곳이 필요»)
  //   서버(ctl.py dev_pin_set)가 SSD AIglass_dashboard/dev_pin.json 에 해시로 둔다 — 어느 PC 에서 열어도 같은 비밀번호.
  //   잊으면 그 파일을 지우면 처음 비밀번호(1234)로 돌아간다 (README).
  var pinDraft = { old: '', n1: '', n2: '' };
  var pinBusy = false;
  function pinCard(h) {
    var PI = (L && L.ctl && L.ctl.pin) || {};
    var d = pinDraft;
    var set = function (k) {
      return function (e) { pinDraft = Object.assign({}, pinDraft); pinDraft[k] = String(e.target.value || '').replace(/\D/g, '').slice(0, 8); extraRender(); };
    };
    var why = !d.old ? '지금 비밀번호를 넣어 주세요' : !/^\d{4,8}$/.test(d.n1) ? '새 비밀번호는 숫자 4~8자리예요' : d.n1 !== d.n2 ? '새 비밀번호 두 칸이 달라요' :
      d.n1 === d.old ? '지금과 같은 비밀번호예요' : '';
    var save = function () {
      if (why || pinBusy) return;
      pinBusy = true; extraRender();
      post('dev-pin-set', { old: d.old, new: d.n1 }).then(function (r) {
        pinBusy = false; pinDraft = { old: '', n1: '', n2: '' };
        if (L && L.ctl) L.ctl.pin = r;
        extraSay('개발자 비밀번호를 바꿨어요 · 다음에 잠금을 풀 때부터 새 비밀번호를 써요', 'ok', 'pin');
      }).catch(function (e) {
        pinBusy = false; pinDraft = Object.assign({}, pinDraft, { old: '' });
        extraSay('바꾸지 못했어요 · ' + e.message, 'bad', 'pin');
      });
    };
    var field = function (k, label) {
      return h('label', { style: 'display:flex;flex-direction:column;gap:6px;font-size:14px;font-weight:600;' }, [label,
        h('input', { type: 'password', inputMode: 'numeric', autoComplete: 'new-password', value: d[k], onInput: set(k), disabled: pinBusy,
          onKeyDown: function (e) { if (e.key === 'Enter') save(); },
          style: 'width:180px;height:44px;padding:0 12px;border-radius:10px;border:1.5px solid #C3CCD7;font-size:18px;letter-spacing:4px;font-family:inherit;' })]);
    };
    var when = PI.changed ? new Date(PI.changed * 1000) : null;
    var pad2 = function (n) { return (n < 10 ? '0' : '') + n; };
    return h('section', { style: X.card, 'aria-label': '개발자 비밀번호' }, [
      h('div', { style: 'display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:8px;margin-bottom:6px;' }, [
        h('h2', { style: X.h }, '개발자 비밀번호'),
        h('span', { style: X.sub + (PI.default ? 'color:#8A4B00;font-weight:600;' : '') }, PI.default ? '아직 처음 비밀번호예요 — 바꿔 주세요' :
          when ? '마지막으로 바꾼 때 ' + (when.getMonth() + 1) + '-' + pad2(when.getDate()) + ' ' + pad2(when.getHours()) + ':' + pad2(when.getMinutes()) : '')]),
      h('div', { style: X.sec }, [
        h('div', { style: X.row + 'align-items:flex-end;' }, [
          field('old', '지금 비밀번호'), field('n1', '새 비밀번호'), field('n2', '새 비밀번호 한 번 더'),
          xbtn(h, pinBusy ? '바꾸는 중…' : '비밀번호 바꾸기', save, 'primary', !!why || pinBusy, why || '서버에 저장해요'),
        ]),
        (d.old || d.n1 || d.n2) && why ? h('div', { style: X.note + 'color:#8A4B00;' }, why) : null,
        h('div', { style: X.note }, '숫자 4~8자리 · 서버에 저장돼 어느 PC 에서 열어도 같아요 · 지금 열린 화면은 그대로이고 다음 잠금부터 새 비밀번호예요. ' +
          '잊으면 서버의 SSD AIglass_dashboard/dev_pin.json 을 지우면 처음 비밀번호로 돌아가요.'),
        xmsg(h, 'pin'),
      ]),
    ]);
  }

  // ---------------------------------------------------------------- 개발자 모드 «정합» 탭 (2026-11-06 사용자 «정합에서는 3D 정합 결과가 상단에 바로 나오고,
  //   그 밑에 로그만 있으면 될 것 같아. 나머지는 불필요») — dc 본문(시연 데이터: 부품 목록 · 알고리즘 · 2D 그림 · 결과 표 · 점수 이력)은 CSS 로 숨기고
  //   (body.live-dbg-align), 탭 줄(main > nav) 바로 뒤에 칸 하나(#live-align-slot)를 끼워 «정합 결과 3D»(detail.js)를 그린다 → 그 밑이 dc «정합 로그».
  //   칸은 dc(preact)가 모르는 노드라 dc 가 다시 그려도 남고, 자리가 어긋나면 extraRender 가 다시 탭 줄 뒤로 옮긴다.
  function alignSlot(P, on) {
    var slot = document.getElementById('live-align-slot');
    var nav = on ? document.querySelector('#app main > nav') : null;
    if (!nav) {
      if (slot) {
        try { P.render(null, slot); } catch (e) { /* 이미 없어진 칸 */ }
        if (slot.parentNode) slot.parentNode.removeChild(slot);
      }
      return;
    }
    if (!slot) { slot = document.createElement('div'); slot.id = 'live-align-slot'; }
    if (slot.parentNode !== nav.parentNode || slot.previousElementSibling !== nav) nav.parentNode.insertBefore(slot, nav.nextSibling);
    var A = L && L.job && L.job.auto, card = null;
    try {
      // 카드는 main 안(이미 좌우 여백 · 칸 사이 16px)이라 바깥 여백을 뺀다
      if (window.LiveDetail) card = window.LiveDetail(P.h, { X: Object.assign({}, X, { card: X.card.replace(/margin:[^;]*;/, 'margin:0;') }), xseg: xseg, xbtn: xbtn,
        rerender: extraRender, last: (A && A.result) || '', only: ['res'] });
    } catch (e) {
      if (window.console) console.error('detail.js', e);
    }
    try { P.render(card, slot); } catch (e) { if (window.console) console.error('live.js 정합 칸', e); }
  }

  // ---------------------------------------------------------------- 개발자 모드 «로봇팔» 탭 (2026-11-05 사용자)
  // dc 탭 목록에는 없는 탭 — installDebug 가 탭 줄(v.tabs)에 «본딩» 다음으로 끼워 넣고, 고르면 dc 본문을 CSS 로 숨긴 뒤
  // 아래에 이 카드(엔진 FR5 상태) + «FR5 관절 3D» (detail.js — /api/fr5/joints 를 0.1초마다 받아 관절각 · 3D 자세)를 그린다.
  var ROBOT_ICON = 'M5 20h9M9.5 20v-3.5M9.5 16.5l2.5-6.5M12 10l5.5-3M17.5 7l2 2.5M12 10a1.8 1.8 0 1 0 0 .01M17.5 7a1.4 1.4 0 1 0 0 .01';
  function robotTabStatus() {
    var f = L && L.fr5;
    if (!fresh()) return ['연결 끊김', '#B42318'];
    if (!f) return ['상태 모름', '#8A4B00'];
    var fc = fr5Chip(f), col = { ok: '#0A6A4A', warn: '#8A4B00', bad: '#B42318' }[fc[0]] || '#4A5565';
    if (fc[0] !== 'ok') return [fc[1], col];
    if (f.job) return ['로봇 작업 중', '#1748A8'];
    if (f.dispense) return ['토출 중', '#8A4B00'];
    if (f.moving) return ['움직이는 중', '#1748A8'];
    return [f.at_home ? '정상 · 홈 자세' : '정상 · 멈춤', col];
  }
  // 탭 줄(v.tabs)에 «로봇팔»을 «본딩» 다음에 끼우고, 다른 탭을 누르면 로봇팔 보기를 끈다 (dc 의 tab 상태는 그대로 두고 화면만 바꿈)
  function robotTabs(comp, tabs) {
    var ON = { border: '1px solid #1F5FD6', bg: '#FFFFFF', shadow: '0 0 0 2px #1F5FD6, 0 12px 26px -16px rgba(31, 95, 214, 0.6)', iconBg: '#1F5FD6', iconFg: '#FFFFFF' };
    var OFF = { border: '1px solid #E2E7EE', bg: '#F8FAFC', shadow: 'none', iconBg: '#EEF1F5', iconFg: '#4A5565' };
    // «작업자 설정» 탭은 뺐다 (2026-11-05 사용자 «없어도 될 것 같고, 인증 · 권한 로그는 로그로») — 인증 · 권한 줄은 «로그» 탭(모듈 «인증» · «권한»)에 그대로 있다
    var out = tabs.filter(function (t) { return t.name !== '작업자 설정'; }).map(function (t) {
      var pick = t.pick;
      return Object.assign({}, t, dbgRobot ? Object.assign({ on: false }, OFF) : {}, {
        pick: function () { if (dbgRobot) { dbgRobot = false; setTimeout(extraRender, 0); } return pick.apply(this, arguments); } });
    });
    var st = robotTabStatus();
    var rt = Object.assign({ kicker: '장비', name: '로봇팔', icon: ROBOT_ICON, on: dbgRobot, status: st[0], statusFg: st[1],
      pick: function () {
        if (dbgRobot) return;
        dbgRobot = true;
        comp.setState({ hov: null });                        // 탭 줄을 다시 그림 (dc 탭 값은 그대로)
        setTimeout(extraRender, 0);
      } }, dbgRobot ? ON : OFF);
    var at = -1;
    out.forEach(function (t, i) { if (t.name === '본딩') at = i; });
    out.splice(at >= 0 ? at + 1 : out.length, 0, rt);
    return out;
  }
  function robotCard(h) {
    var f = (L && L.fr5) || null;
    var fc = fr5Chip(f);
    var T3 = { ok: ['#E5F4EC', '#0A6A4A'], warn: ['#FFF1DB', '#8A4B00'], bad: ['#FDECEA', '#B42318'], run: ['#EAF1FE', '#1748A8'], idle: ['#F0F2F5', '#4A5565'] };
    var yn = function (v, yes, no, badNo) { return v == null ? ['모름', 'idle'] : v ? [yes, 'ok'] : [no, badNo ? 'bad' : 'idle']; };
    var cell = function (k, pair, sub) {
      var c = T3[pair[1]] || T3.idle;
      return h('div', { style: 'display:flex;flex-direction:column;gap:4px;padding:12px 14px;border-radius:14px;background:#F7F9FC;border:1px solid #E8ECF1;min-width:0;' }, [
        h('span', { style: 'font-size:13px;color:#5B6573;' }, k),
        h('span', { style: 'align-self:flex-start;padding:3px 10px;border-radius:999px;font-size:14px;font-weight:700;background:' + c[0] + ';color:' + c[1] + ';' }, pair[0]),
        sub ? h('span', { style: 'font-size:12px;color:#5B6573;overflow-wrap:anywhere;' }, sub) : null]);
    };
    var head = h('div', { style: 'display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:8px;margin-bottom:6px;' }, [
      h('h2', { style: X.h }, '로봇팔 현재 상태 (실장비)'),
      h('span', { style: X.sub }, f ? 'FR5 다리 · ' + (f.joints_age != null ? Math.round(f.joints_age * 1000) + ' ms 전 관절값' : '관절값 시각 모름') : '')]);
    if (!f) return h('section', { style: X.card, 'aria-label': '로봇팔 현재 상태' }, [head, h('div', { style: X.note }, fresh() ? '엔진에서 FR5 상태를 아직 못 받았어요' : '실데이터가 끊겨 있어요')]);
    var J = f.job;
    var cells = [
      cell('종합', [fc[1], fc[0]], f.hint || ''),
      cell('컨트롤러 연결', yn(f.reachable, '연결됨', '안 됨', true)),
      cell('비상정지', f.estop_released == null ? ['모름', 'idle'] : f.estop_released ? ['풀림', 'ok'] : ['눌림', 'bad'], f.interlock ? '토출 차단 · ' + (f.interlock_reason || '') : ''),
      cell('활성화', yn(f.enabled, '켜짐', '꺼짐', true)),
      cell('제어', yn(f.control_running, '도는 중', '멈춤', true)),
      cell('관절값', yn(f.joints_fresh, '받는 중', '끊김', true)),
      cell('자세', f.moving ? ['움직이는 중', 'run'] : f.at_home ? ['홈 자세', 'ok'] : f.at_home === false ? ['홈 아님', 'idle'] : ['모름', 'idle']),
      cell('디스펜서 토출', f.dispense ? ['토출 중', 'warn'] : f.dispense === false ? ['꺼짐', 'idle'] : ['모름', 'idle']),
      cell('지금 작업', J ? [J.stage === 'home' ? '홈 복귀' : J.stage === 'run' ? '로봇 실행' : J.stage === 'verify' ? '검증' : (J.stage || '작업'), 'run'] : (f.busy || []).length ? ['다른 작업', 'warn'] : ['없음', 'idle'],
        J ? String(J.name || '') : (f.busy || []).join(', ')),
    ];
    if (f.recovery && f.recovery !== 'idle') cells.push(cell('복구', [f.recovery, 'warn'], f.recovery_msg || ''));
    return h('section', { style: X.card, 'aria-label': '로봇팔 현재 상태' }, [head,
      h('div', { style: X.sec }, [
        h('div', { style: 'display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px;' }, cells),
        h('div', { style: X.note }, '보기만 해요 · 활성화(복구) · 홈 복귀는 «장비 상태» 화면, 정지는 작업 화면이나 «본딩» 탭. 관절각 · 3D 자세는 아래 «FR5 관절 3D» (0.1초마다 받아요).'),
      ]),
      robotLog(h)]);
  }
  // 로봇팔 탭: 최근 로봇 이벤트 (상태 변화 · 드라이버 ERROR/WARN · 로봇 작업 줄) — 전체는 «로그» 탭 모듈 «로봇»
  function robotLog(h) {
    var rows = EVS.list.filter(function (e) { return e.mod === 'robot'; }).slice(-14).reverse();
    var tone = { INFO: ['transparent', '#1748A8'], WARN: ['#FFF9EE', '#8A4B00'], ERROR: ['#FFF4F3', '#B42318'] };
    return h('div', { style: X.sec }, [
      h('div', { style: 'display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:8px;' }, [
        h('h3', { style: 'margin:0;font-size:16px;font-weight:700;' }, '로봇팔 기록'),
        h('span', { style: X.sub }, EVS.err ? '기록을 못 받았어요 · ' + EVS.err : '최근 ' + rows.length + '개 · 최신순 · 전체는 «로그» 탭 (모듈 «로봇»)')]),
      rows.length ? h('div', { style: 'display:flex;flex-direction:column;' }, rows.map(function (e) {
        var c = tone[e.lv] || tone.INFO;
        return h('div', { key: e.seq, style: 'display:grid;grid-template-columns:128px 64px minmax(0,1fr);gap:10px;align-items:baseline;padding:7px 8px;border-bottom:1px solid #EEF1F5;font-size:14px;background:' + c[0] + ';' }, [
          h('span', { style: 'font-family:\'IBM Plex Mono\',monospace;font-size:13px;color:#4A5565;' }, mdhms(toClient(e.ts))),
          h('span', { style: 'font-weight:700;font-size:13px;color:' + c[1] + ';' }, e.lv),
          h('span', { style: 'min-width:0;overflow-wrap:anywhere;' }, [e.msg, e.kv ? h('div', { style: 'font-size:12px;color:#5B6573;' }, e.kv) : null])]);
      })) : h('div', { style: X.note }, EVS.got ? '아직 로봇 기록이 없어요' : '기록을 불러오는 중…'),
    ]);
  }


  function extraRender() {
    var P = window.preact;
    if (!P || !document.body) return;
    var pg = page();
    var want = isLive() && L && (pg === 'status' || pg === 'debug');
    // dc 화면의 맨 바깥 칸이 min-height:100vh 라 짧은 화면(장비 상태)에서는 덧붙인 칸이 한 화면 아래로 밀린다 → 그때만 풀기 (배경색은 body 와 같음)
    if (!document.getElementById('live-x-style')) {
      var stl = document.createElement('style');
      stl.id = 'live-x-style';
      stl.textContent = 'body.live-x #app > div { min-height: 0 !important; }\n' +
        // «로봇팔» 탭을 볼 때는 dc 본문(지금 dc 탭의 시연 화면)을 숨기고 아래 덧붙인 칸만
        'body.live-dbg-robot #app main > nav ~ * { display: none !important; }\n' +
        // «정합» 탭: dc 본문(시연 데이터 칸들)만 숨기고 «정합 로그»(section)와 탭 줄 밑 «정합 결과 3D» 칸(#live-align-slot)은 그대로 (alignSlot)
        'body.live-dbg-align #app main > nav ~ div:not(#live-align-slot) { display: none !important; }';
      document.head.appendChild(stl);
    }
    document.body.classList.toggle('live-x', !!want);
    document.body.classList.toggle('live-on', !!(isLive() && L));               // 실데이터 화면 (노즐 설정 창 메모 숨김 등)
    document.body.classList.toggle('live-dbg-robot', !!want && pg === 'debug' && dbgRobot && !dbgLocked);
    var alignOn = !!want && pg === 'debug' && dbgTab === 'align' && !dbgRobot && !dbgLocked;
    document.body.classList.toggle('live-dbg-align', alignOn);
    alignSlot(P, alignOn);
    var stOn = !!want && pg === 'status';
    document.body.classList.toggle('live-status', stOn);
    if (stOn) statusSlots(P);                                                  // 장비 상태: 카드 안 «장비 제어»에 조작 넣기
    if (!extraEl) {
      if (!want || stOn) return;
      extraEl = document.createElement('div');
      extraEl.id = 'live-extra';
      var app = document.getElementById('app');
      if (app && app.parentNode) app.parentNode.insertBefore(extraEl, app.nextSibling); else document.body.appendChild(extraEl);
    }
    try {
      P.render(want && pg === 'debug' ? debugExtra(P.h) : null, extraEl);   // 장비 상태에는 아래 덧붙인 칸 없음 (조작은 카드 안으로)
    } catch (e) {
      if (window.console) console.error('live.js extra', e);
    }
  }

  // ---------------------------------------------------------------- 새 화면 코드 자동 반영 (2026-11-06)
  // 열어 둔 화면은 처음 읽은 코드로 계속 돌아서, 고친 뒤에도 예전 화면이 보였다. 20초마다 화면 파일(HEAD — 바뀐 시각·크기)을 보고
  // 바뀌었으면, 작업이 돌지 않고 · 대화상자가 없고 · 입력 중이 아니고 · 15초 안에 누른 게 없을 때 새로 고친다. 그 전까지는 위쪽에 작은 안내.
  var CODE_FILES = ['index.html', 'js/live.js', 'js/dc-runtime.js', 'js/detail.js', 'dc/Main.dc.html', 'dc/Status.dc.html', 'dc/Debug.dc.html', 'dc/StageView.dc.html'];
  var CODE = { base: null, pending: false, el: null, lastInput: 0 };
  ['pointerdown', 'keydown'].forEach(function (ev) { window.addEventListener(ev, function () { CODE.lastInput = Date.now(); }, { capture: true, passive: true }); });
  function codeStamp() {
    return Promise.all(CODE_FILES.map(function (f) {
      return fetch(f, { method: 'HEAD', cache: 'no-store' })
        .then(function (r) { return r.ok ? (r.headers.get('Last-Modified') || '') + '/' + (r.headers.get('Content-Length') || '') : ''; })
        .catch(function () { return ''; });
    })).then(function (a) { return a.join('|'); });
  }
  function codeSafe() {
    var C = L && L.ctl;
    if ((C && C.job && C.job.state === 'running') || (L && L.job && L.job.auto && L.job.auto.state === 'running')) return false;
    if (document.querySelector('[role="dialog"], [role="alertdialog"]')) return false;
    var a = document.activeElement;
    if (a && /^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName)) return false;
    return Date.now() - CODE.lastInput > 15000;
  }
  function codeBanner() {
    if (CODE.el || !document.body) return;
    var b = CODE.el = document.createElement('div');
    b.id = 'live-code-banner';
    b.setAttribute('role', 'status');
    b.style.cssText = 'position:fixed;top:12px;left:50%;transform:translateX(-50%);z-index:2147483001;display:flex;align-items:center;gap:10px;padding:8px 8px 8px 14px;' +
      'border-radius:999px;background:#121722;color:#FFFFFF;box-shadow:0 10px 28px -12px rgba(16,24,40,.55);' +
      "font:600 13px/1.3 'IBM Plex Sans KR','Noto Sans CJK KR',system-ui,sans-serif;";
    b.innerHTML = '<span>새 화면이 준비됐어요 · 작업이 끝나면 새로 고쳐요</span>';
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = '지금 새로 고침';
    btn.style.cssText = 'height:30px;padding:0 12px;border:none;border-radius:999px;background:#FFFFFF;color:#121722;font:inherit;cursor:pointer;';
    btn.onclick = function () { location.reload(); };
    b.appendChild(btn);
    document.body.appendChild(b);
  }
  function codeCheck() {
    if (location.protocol === 'file:') return;
    codeStamp().then(function (st) {
      if (!st.replace(/[|/]/g, '')) return;                 // 서버가 안 받음 (다시 띄우는 중 등) — 다음에
      if (CODE.base == null) { CODE.base = st; return; }
      if (st !== CODE.base) CODE.pending = true;
      if (!CODE.pending) return;
      if (codeSafe()) location.reload();
      else codeBanner();
    });
  }
  setTimeout(codeCheck, 4000);
  setInterval(codeCheck, 20000);

  window.DCLive = {
    install: function (name, Comp) {
      try {
        if (name === 'Main') { installMain(Comp); pinGate(Comp.prototype); }        // 개발자 모드 비밀번호 창은 서버 확인 (pinGate)
        else if (name === 'Status') { installStatus(Comp); pinGate(Comp.prototype); }
        else if (name === 'Debug') installDebug(Comp);
        else if (name === 'StageView') installStage(Comp);
      } catch (e) {
        if (window.console) console.error('live.js: ' + name + ' 연결 실패', e);
      }
    },
    snapshot: function () { return L; },
    isLive: isLive,
  };

  window.addEventListener('hashchange', function () { badge(); setTimeout(extraRender, 50); });
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', badge);
  poll();
})();

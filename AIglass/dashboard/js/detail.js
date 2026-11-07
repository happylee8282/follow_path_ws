/*
 * detail.js — 개발자 모드(#/Debug) 아래 «상세 화면» 카드: 정합 결과 3D · 촬영 PCD · 토출 기록(골라 ZIP · CSV) · FR5 관절 3D 를 이 화면 모양 그대로 보인다.
 * (2026-11-05 사용자 «상세 화면(예전 오차보정 화면)을 개발자 모드에 지금 UI 디자인을 유지해서 넣어줘», 같은 날 «예전 것 지워 — 토출 기록 내려받기·FR5 관절 3D 는
 *  새 대시보드 UI 로 넣어줘»: 옛 상세 화면(ec 폴더)과 예전 서버는 지움)
 *
 * live.js 의 debugExtra 가 window.LiveDetail(h, ctx) 를 불러 카드 하나를 받는다 (ctx: X 스타일 · xseg · xbtn · rerender · last).
 * 데이터는 옛 상세 화면과 같은 API (engine.Routes, 읽기만):
 *   /api/inputs (정합 결과 · 스캔 목록), /api/result?name= (결과 폴더의 viewer.json),
 *   /out/<결과>/viewer_scan.bin (지그 좌표 실측 x,y,z,dev float32), /api/scan_points?f= (스캔 PCD 점, 카메라 좌표),
 *   /api/runs (토출 기록), /api/image2d?f= (촬영 때 같이 찍은 2D), /api/export?ids=…[&pcd=1][&only=csv][&check=1] (고른 토출 기록 ZIP · 표 CSV · 크기),
 *   /api/fr5/model · /fr5/mesh/<링크>.STL · /api/fr5/joints · /api/cad_mesh (FR5 관절 3D).
 * 3D 는 /vendor/three.min.js · OrbitControls.js (three.js r128) 를 처음 열 때 불러온다. 조작(POST)은 없다 (내려받기는 GET).
 * 주소로 바로 열기: #/Debug?detail=res|scan|run|fr5 (&res=<결과 이름>, &pcd=<스캔 PCD 경로>).
 */
(function () {
  'use strict';

  var PER = 10;                           // 목록 한 쪽에 보일 줄 수
  var PART = { 1: '안경테', 2: 'L 스피커', 3: 'R 스피커', 4: 'L 안경다리', 5: 'R 안경다리' };
  var DEV_MM = 0.5;                       // 정합 결과 실측 점 색: 실측 − CAD 가 이 값이면 끝 색 (옛 작업 화면 기본 범위와 같게)
  var COL = { tx: '#121722', sub: '#5B6573', dim: '#8A94A3', line: '#EEF1F5', edge: '#E2E7EE', blue: '#1F5FD6', link: '#1748A8',
    ok: '#0A6A4A', bad: '#B42318', warn: '#B54708', bg: '#F5F7FA', chip: '#EEF1F5' };

  var S = {
    tab: 'res',                           // res = 정합 결과 3D · scan = 촬영 PCD · run = 토출 기록
    results: null, scans: null, runs: null,
    listBusy: false, runBusy: false, listErr: '', runErr: '',
    res: '', autoRes: true,               // 고른 정합 결과 · 직접 고르기 전에는 마지막 작업 결과를 따라간다
    view: null,                           // 3D 에 띄운 것 {kind: 'res'|'pcd', key, title, info, kpis, notes, legend}
    want: '',                             // 불러오는 중인 것의 key
    loading: '', err: '',
    layers: { scan: true, p0: true, p: true, diff: true, cad: false, act: false, jig: false },
    scanCol: 'dev',                       // 정합 결과 실측 점 색: dev = CAD 와 차이 · plain = 단색 (2026-11-05 사용자 «설계와 실제의 차이를 각각»)
    diffX: 10,                            // 경로 차이 선(설계 → 보정) 길이 배율 — 색은 실제 크기
    page: { scan: 0, run: 0 },
    rf: { per: 'all', noz: '', disp: false, pcd: false },   // 토출 기록 거르기 (기간 today·yest·7d·all · 노즐 · 토출한 것만) · ZIP 에 스캔 PCD
    sel: {},                              // 고른 토출 기록 rid → true (거르기·쪽을 바꿔도 남는다)
    exp: '',                              // 내려받기 준비 중 안내
  };
  var C = null;                           // live.js 가 넘긴 것
  var T = null;                           // three.js {r, scene, cam, ctl, group, layer, host, ro, w, h}
  var threeP = null;

  function rr() { if (C && C.rerender) C.rerender(); }
  function later(fn) { setTimeout(fn, 0); }   // 그리는 도중에 다시 그리지 않게
  function enc(s) { return encodeURIComponent(s); }
  function base(p) { return String(p || '').split('/').pop(); }
  function pad(n) { return (n < 10 ? '0' : '') + n; }
  function when(sec) {
    var d = new Date(Number(sec) * 1000);
    if (!isFinite(d.getTime())) return ['', ''];
    return [pad(d.getMonth() + 1) + '-' + pad(d.getDate()), pad(d.getHours()) + ':' + pad(d.getMinutes()) + ':' + pad(d.getSeconds())];
  }
  function num(v, d) { var x = Number(v); return isFinite(x) ? x.toFixed(d) : '–'; }
  function getJSON(u) {
    return fetch(u, { cache: 'no-store' }).then(function (r) {
      if (r.ok) return r.json();
      return r.json().catch(function () { return {}; }).then(function (j) { throw new Error(j.error || r.statusText || String(r.status)); });
    });
  }

  // ---------------------------------------------------------------- 목록
  function loadLists() {
    if (S.listBusy) return;
    S.listBusy = true; S.listErr = '';
    getJSON('/api/inputs').then(function (d) {
      S.results = (d.results || []).slice().sort(function (a, b) { return b.mtime - a.mtime; });
      S.scans = (d.scans || []).slice().sort(function (a, b) { return b.time - a.time; });
    }).catch(function (e) { S.listErr = e.message; if (!S.results) S.results = []; if (!S.scans) S.scans = []; })
      .then(function () { S.listBusy = false; rr(); });
  }
  function loadRuns() {
    if (S.runBusy) return;
    S.runBusy = true; S.runErr = '';
    getJSON('/api/runs').then(function (d) {
      S.runs = (d.runs || []).slice().sort(function (a, b) { return Number(b.started) - Number(a.started); });
      var have = {};
      S.runs.forEach(function (r) { have[r.rid] = 1; });
      Object.keys(S.sel).forEach(function (k) { if (!have[k]) delete S.sel[k]; });
    }).catch(function (e) { S.runErr = e.message; if (!S.runs) S.runs = []; })
      .then(function () { S.runBusy = false; rr(); });
  }

  // ---------------------------------------------------------------- 3D
  function loadScript(src) {
    return new Promise(function (ok, no) {
      var s = document.createElement('script');
      s.src = src; s.onload = ok; s.onerror = function () { no(new Error(src + ' 를 못 읽었어요')); };
      document.head.appendChild(s);
    });
  }
  function ensureThree() {
    if (window.THREE && window.THREE.OrbitControls) return Promise.resolve();
    if (!threeP) threeP = loadScript('/vendor/three.min.js').then(function () { return loadScript('/vendor/OrbitControls.js'); })
      .catch(function (e) { threeP = null; throw e; });
    return threeP;
  }
  function initT() {
    if (T) return;
    var THREE = window.THREE, r;
    try { r = new THREE.WebGLRenderer({ antialias: true }); }
    catch (e) { throw new Error('이 브라우저에서 3D(WebGL)를 쓸 수 없어요 · Jetson 화면의 Chromium 은 --enable-unsafe-swiftshader 로 켜야 해요'); }
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    r.domElement.style.cssText = 'display:block;width:100%;height:100%;';
    var scene = new THREE.Scene();
    scene.background = new THREE.Color(0xF5F7FA);
    var cam = new THREE.PerspectiveCamera(35, 1, 0.5, 5000);
    var group = new THREE.Group();
    scene.add(group);
    T = { r: r, scene: scene, cam: cam, ctl: null, upKey: '', group: group, layer: {}, host: null, ro: null, w: 0, h: 0, home: null };
    setUp([0, 1, 0]);
    r.domElement.addEventListener('wheel', wheelZoom, { passive: false });
    r.domElement.addEventListener('dblclick', pickCenter);
    if (S.host) attach(S.host);
  }
  // 마우스 조작 (2026-11-06 사용자 «마우스로 움직이며 보려는데 생각대로 안 움직임»)
  //   OrbitControls(r128)는 회전축(camera.up)을 만들 때 한 번만 읽는다. 정합 결과 · FR5 는 로봇 좌표라 위 = z 인데 컨트롤은 y 축으로
  //   돌아서, 좌우로 끌면 수평축으로 굴러가고 위아래로 끌면 끝에서 걸렸다 → 위 방향이 바뀌면 컨트롤을 새로 만든다.
  //   더해서: 휠 = 마우스가 가리키는 곳으로 확대 · 축소, 두 번 클릭 = 그 점을 회전 중심(화면 가운데)으로.
  function setUp(u) {
    var THREE = window.THREE, key = u.join(',');
    if (T.ctl && T.upKey === key) return;
    var tgt = T.ctl ? T.ctl.target.clone() : new THREE.Vector3();
    if (T.ctl) T.ctl.dispose();
    T.cam.up.set(u[0], u[1], u[2]);
    var ctl = new THREE.OrbitControls(T.cam, T.r.domElement);
    ctl.enableDamping = false; ctl.screenSpacePanning = true;
    ctl.enableZoom = false;                // 휠은 wheelZoom (마우스 쪽으로)
    ctl.mouseButtons = { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.PAN, RIGHT: THREE.MOUSE.PAN };
    ctl.target.copy(tgt);
    ctl.addEventListener('change', onMove);
    T.ctl = ctl; T.upKey = key;
  }
  function onMove() {                      // 가까이 가도 앞이 잘리지 않게 near 를 거리에 맞춘다
    var d = T.cam.position.distanceTo(T.ctl.target), H = T.home;
    var near = Math.max(d / 200, (H ? H.dist : d) / 20000), far = Math.max((H ? H.dist : d) * 30, d * 30);
    if (Math.abs(near - T.cam.near) > near * 0.05 || far !== T.cam.far) { T.cam.near = near; T.cam.far = far; T.cam.updateProjectionMatrix(); }
    draw();
  }
  function ndcOf(e) {
    var b = T.r.domElement.getBoundingClientRect();
    return new window.THREE.Vector2((e.clientX - b.left) / b.width * 2 - 1, -(e.clientY - b.top) / b.height * 2 + 1);
  }
  function wheelZoom(e) {
    if (!T || !T.ctl) return;
    e.preventDefault();
    var THREE = window.THREE;
    var dy = e.deltaY * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1);
    var k = Math.min(2, Math.max(0.5, Math.exp(dy * 0.0015)));        // 휠 한 칸(100) ≈ 14 % 확대 · 16 % 축소
    var d = T.cam.position.distanceTo(T.ctl.target), H = T.home, ref = H ? H.dist : d;
    if ((k < 1 && d * k < ref / 500) || (k > 1 && d * k > ref * 20)) return;
    var ray = new THREE.Raycaster();
    ray.setFromCamera(ndcOf(e), T.cam);
    var plane = new THREE.Plane().setFromNormalAndCoplanarPoint(T.cam.getWorldDirection(new THREE.Vector3()), T.ctl.target);
    var p = new THREE.Vector3();
    if (!ray.ray.intersectPlane(plane, p)) p.copy(T.ctl.target);
    T.cam.position.sub(p).multiplyScalar(k).add(p);     // 마우스 아래 점은 화면에서 그 자리에 그대로
    T.ctl.target.sub(p).multiplyScalar(k).add(p);
    T.ctl.update();
  }
  function shown(o) { for (; o; o = o.parent) if (!o.visible) return false; return true; }
  function pickCenter(e) {
    if (!T || !T.ctl) return;
    var THREE = window.THREE, ray = new THREE.Raycaster();
    var d = T.cam.position.distanceTo(T.ctl.target);
    ray.params.Points.threshold = d * 0.006; ray.params.Line.threshold = d * 0.004;
    ray.setFromCamera(ndcOf(e), T.cam);
    var hit = ray.intersectObjects(T.group.children, true).filter(function (x) { return shown(x.object); })[0];
    if (!hit) return;
    var dv = hit.point.clone().sub(T.ctl.target);
    T.ctl.target.add(dv); T.cam.position.add(dv);         // 보는 방향 · 거리는 그대로, 그 점이 화면 가운데 · 회전 중심
    T.ctl.update();
  }
  function draw() { if (T && T.host && T.host.isConnected) T.r.render(T.scene, T.cam); }
  function resize() {
    if (!T || !T.host) return;
    var w = T.host.clientWidth, h = T.host.clientHeight;
    if (!w || !h) return;
    if (w !== T.w || h !== T.h) {
      T.r.setSize(w, h, false); T.cam.aspect = w / h; T.cam.updateProjectionMatrix(); T.w = w; T.h = h;
    }
    draw();
  }
  function attach(host) {
    if (!host || !T) return;
    if (T.r.domElement.parentNode !== host) host.appendChild(T.r.domElement);
    T.host = host;
    if (!T.ro && window.ResizeObserver) T.ro = new ResizeObserver(resize);
    if (T.ro && T.roHost !== host) { if (T.roHost) T.ro.unobserve(T.roHost); T.ro.observe(host); T.roHost = host; }
    resize();
  }
  function hostRef(el) { if (el) { S.host = el; attach(el); } }   // 함수가 늘 같아야 preact 가 매번 null 로 부르지 않는다
  function clearGroup() {
    if (!T) return;
    T.res = null;
    while (T.group.children.length) {
      var o = T.group.children.pop();
      if (o.userData && o.userData.own) o.traverse(function (x) { if (x !== o) { if (x.geometry) x.geometry.dispose(); if (x.material) x.material.dispose(); } });
      if (o.geometry) o.geometry.dispose();
      if (o.material) o.material.dispose();
    }
    T.layer = {};
  }
  function pointsObj(pos, col, size) {
    var THREE = window.THREE, g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    return new THREE.Points(g, new THREE.PointsMaterial({ size: size, sizeAttenuation: false, vertexColors: true }));
  }
  function segObj(seg, color) {
    var THREE = window.THREE, g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(seg), 3));
    var o = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: color, depthTest: false, transparent: true, opacity: 0.95 }));
    o.renderOrder = 2;                    // 실측 점에 가려도 경로는 보이게
    return o;
  }
  function dotObj(pts, color, size) {      // 경로 선이 1 px 라 실측 점 사이에서 잘 안 보여 꼭짓점을 굵게 겹친다
    var THREE = window.THREE, g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pts), 3));
    var o = new THREE.Points(g, new THREE.PointsMaterial({ color: color, size: size, sizeAttenuation: false, depthTest: false, transparent: true }));
    o.renderOrder = 3;
    return o;
  }
  function applyLayers() {
    if (!T) return;
    ['scan', 'p0', 'p', 'diff', 'cad', 'act', 'jig'].forEach(function (k) {
      if (T.layer[k]) T.layer[k].visible = !!S.layers[k];
      if (T.layer[k + 'd']) T.layer[k + 'd'].visible = !!S.layers[k];
    });
    draw();
  }
  function frame(lo, hi, up, dir) {
    var THREE = window.THREE;
    var c = new THREE.Vector3((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
    var r = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1) * 0.6;
    var dist = r / Math.tan(T.cam.fov * Math.PI / 360) * 1.15;
    T.home = { c: c, up: up, dir: dir, dist: dist };
    goHome();
  }
  function goHome() {
    if (!T || !T.home) return;
    var H = T.home, THREE = window.THREE;
    var d = new THREE.Vector3(H.dir[0], H.dir[1], H.dir[2]).normalize().multiplyScalar(H.dist);
    setUp(H.up);
    T.cam.near = H.dist / 200; T.cam.far = H.dist * 30;
    T.cam.position.copy(H.c).add(d);
    T.cam.updateProjectionMatrix();
    T.ctl.target.copy(H.c);
    T.ctl.update();
    draw();
  }
  function turbo(t) {                     // 옛 기록 화면(log.js)과 같은 색 (가까움 = 빨강)
    t = Math.min(1, Math.max(0, t));
    var r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
    var g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
    var b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
    return [r, g, b].map(function (v) { return Math.min(1, Math.max(0, v)); });
  }
  var NEU = [0.80, 0.82, 0.85], NEG = [0.20, 0.45, 0.95], POS = [0.95, 0.25, 0.22], NAN = [0.30, 0.33, 0.38];   // 옛 작업 화면 devColor 와 같은 색
  function devColor(dv, out, i) {
    if (!isFinite(dv)) { out[i] = NAN[0]; out[i + 1] = NAN[1]; out[i + 2] = NAN[2]; return; }
    var t = Math.max(-1, Math.min(1, dv / DEV_MM)), e = t < 0 ? NEG : POS, a = Math.abs(t);
    out[i] = NEU[0] + (e[0] - NEU[0]) * a; out[i + 1] = NEU[1] + (e[1] - NEU[1]) * a; out[i + 2] = NEU[2] + (e[2] - NEU[2]) * a;
  }

  function startLoad(key, title, kind, work) {
    S.want = key; S.loading = kind === 'res' ? '정합 결과를 불러오는 중…' : 'PCD 를 불러오는 중…'; S.err = '';
    S.view = { kind: kind, key: key, title: title };
    rr();
    ensureThree().then(function () { initT(); return work(); }).then(function (v) {
      if (S.want !== key) return;
      S.view = v; S.loading = ''; rr(); later(resize);
    }).catch(function (e) {
      if (S.want !== key) return;
      S.loading = ''; S.err = e.message; rr();
    });
  }

  function showResult(name) {
    if (!name) return;
    var key = 'res:' + name;
    if (S.want === key && !S.err && (S.loading || (S.view && S.view.key === key))) return;
    startLoad(key, name, 'res', function () {
      return getJSON('/api/result?name=' + enc(name)).then(function (v) {
        return fetch('/out/' + enc(name) + '/' + enc((v.scan && v.scan.file) || 'viewer_scan.bin'), { cache: 'no-store' }).then(function (r) {
          if (!r.ok) throw new Error('실측 점을 못 읽었어요 (' + r.status + ')');
          return r.arrayBuffer();
        }).then(function (buf) { return buildResult(name, v, buf); });
      });
    });
  }
  function buildResult(name, v, buf) {
    if (S.want !== 'res:' + name) return S.view;
    clearGroup();
    var fields = (v.scan && v.scan.fields) || ['x', 'y', 'z', 'dev'], nf = fields.length, di = fields.indexOf('dev');
    var f = new Float32Array(buf), n = Math.floor(f.length / nf);
    var pos = new Float32Array(n * 3), col = new Float32Array(n * 3), dev = new Float32Array(n);
    for (var i = 0; i < n; i++) {
      pos[3 * i] = f[nf * i]; pos[3 * i + 1] = f[nf * i + 1]; pos[3 * i + 2] = f[nf * i + 2];
      dev[i] = di >= 0 ? f[nf * i + di] : 0;
    }
    T.layer.scan = pointsObj(pos, col, 1.5);
    T.group.add(T.layer.scan);
    T.res = { n: n, dev: dev, pairs: [] };
    scanColors();
    var P = v.path || {}, P0 = P.P0 || [], P1 = P.P || [], disp = P.disp || [], lab = P.label || [];
    var s0 = [], s1 = [], d0 = [], d1 = [], lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (var q = 0; q < P1.length; q++) {
      if (!disp[q]) continue;
      if (P0[q]) d0.push(P0[q][0], P0[q][1], P0[q][2]);
      d1.push(P1[q][0], P1[q][1], P1[q][2]);
      if (P0[q] && P1[q]) T.res.pairs.push([P0[q], P1[q], Math.hypot(P1[q][0] - P0[q][0], P1[q][1] - P0[q][1], P1[q][2] - P0[q][2])]);
    }
    for (var j = 0; j + 1 < P1.length; j++) {
      if (!(disp[j] && disp[j + 1]) || lab[j] !== lab[j + 1]) continue;
      if (P0[j] && P0[j + 1]) s0.push(P0[j][0], P0[j][1], P0[j][2], P0[j + 1][0], P0[j + 1][1], P0[j + 1][2]);
      s1.push(P1[j][0], P1[j][1], P1[j][2], P1[j + 1][0], P1[j + 1][1], P1[j + 1][2]);
      for (var k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], P1[j][k]); hi[k] = Math.max(hi[k], P1[j][k]); }
    }
    if (s0.length) { T.layer.p0 = segObj(s0, 0x6B7585); T.group.add(T.layer.p0); }
    if (d0.length) { T.layer.p0d = dotObj(d0, 0x6B7585, 3); T.group.add(T.layer.p0d); }
    if (s1.length) { T.layer.p = segObj(s1, 0x1F5FD6); T.group.add(T.layer.p); }
    if (d1.length) { T.layer.pd = dotObj(d1, 0x1F5FD6, 4); T.group.add(T.layer.pd); }
    if (T.res.pairs.length) { T.layer.diff = diffObj(); T.group.add(T.layer.diff); }
    if (!isFinite(lo[0])) {                // 토출 구간이 없으면 실측 전체로
      T.layer.scan.geometry.computeBoundingBox();
      var bb = T.layer.scan.geometry.boundingBox;
      lo = [bb.min.x, bb.min.y, bb.min.z]; hi = [bb.max.x, bb.max.y, bb.max.z];
    }
    applyLayers();
    frame(lo, hi, [0, 0, 1], [0.18, -0.62, 1.0]);   // 옛 작업 화면 DEF_DIR
    var sm = v.summary || {}, rc = v.robot_check || {}, c8 = v.c8 || null, jig = v.jig || {};
    var kpis = [
      { k: '정합', v: (v.algorithm || sm.algorithm || '–') + (c8 ? ' (정합 2번)' : ' (정합 1번)') },
      { k: '결과', v: v.failed ? '정합 실패' : '보정 경로 있음', tone: v.failed ? 'bad' : 'ok' },
      { k: 'fitness', v: num(v.fitness, 3) },
      { k: '판 RMS', v: num(jig.plate_rms_mm, 3) + ' mm' },
      { k: '최대 이동', v: num(sm.move_max_mm, 2) + ' mm' },
      { k: '로봇 검사', v: rc.ok ? '통과' : rc.ok === false ? '실패' : '–', tone: rc.ok ? 'ok' : rc.ok === false ? 'bad' : '' },
    ];
    if (c8) kpis.push({ k: '경로 검사', v: c8.path_ok ? '통과' : '실패', tone: c8.path_ok ? 'ok' : 'bad' });
    if (c8 && c8.needle_jig_min_mm != null) kpis.push({ k: '니들–지그', v: num(c8.needle_jig_min_mm, 3) + ' mm' });
    var mags = T.res.pairs.map(function (x) { return x[2]; }).sort(function (a, b) { return a - b; });
    if (mags.length) kpis.push({ k: '경로 차이 (설계 → 보정)', v: '중앙 ' + num(mags[Math.floor(mags.length / 2)], 2) + ' · p95 ' + num(mags[Math.min(mags.length - 1, Math.floor(mags.length * 0.95))], 2) +
      ' · 최대 ' + num(mags[mags.length - 1], 2) + ' mm' });
    var zones = [];
    (P.zone || []).forEach(function (z) { if (z && z !== 'JIG' && zones.indexOf(z) < 0) zones.push(z); });
    later(function () { resCad(name, v, zones); });   // 설계 CAD 부품 · 실물 부품 위치 · 지그 (따로 불러옴 — 점 · 경로는 먼저 보임)
    var shown = v.scan && v.scan.n ? v.scan.n : n;
    return {
      kind: 'res', key: 'res:' + name, title: name,
      info: (v.created || '') + ' · 실측 점 ' + shown.toLocaleString() + ' 개 표시' + (v.scan && v.scan.n_total ? ' (전체 ' + v.scan.n_total.toLocaleString() + ')' : ''),
      kpis: kpis, notes: (v.warnings || []).slice(0, 4), legend: 'dev', cadMsg: 'CAD 부품을 불러오는 중…',
    };
  }

  // ---------------------------------------------------------------- 설계 · 실제 · 차이 (2026-11-05 사용자 «정합 결과 3D 에서 설계와 실제의 차이를 각각 추가해서»)
  //   설계 = CAD 부품(설계 위치) · 설계 경로(P0) · 지그 CAD   실제 = 실측 점 · 실물 부품 위치(정합이 찾은 자세 T_part_<부품>.txt: x_실제 = M·x_CAD) · 보정 경로(P)
  //   차이 = 실측 점 색(실측 − CAD) · 경로 차이 선(같은 경로점의 설계 → 보정, 길이 배율 diffX, 색 = 실제 크기)
  var DIFF_MM = 1.0;                      // 경로 차이 선 색: 이만큼이면 끝 색 (빨강)
  var PLAIN = [0.45, 0.50, 0.57];         // 실측 점 단색
  var MESHC = {};                         // 지그 CAD 메시 (메시 이름 · 뺀 부품) → parseMesh 결과
  function scanColors() {
    if (!T || !T.res || !T.layer.scan) return;
    var a = T.layer.scan.geometry.getAttribute('color'), col = a.array, dev = T.res.dev;
    for (var i = 0; i < T.res.n; i++) {
      if (S.scanCol === 'dev') devColor(dev[i], col, 3 * i);
      else { col[3 * i] = PLAIN[0]; col[3 * i + 1] = PLAIN[1]; col[3 * i + 2] = PLAIN[2]; }
    }
    a.needsUpdate = true;
  }
  function diffRGB(m) { var t = Math.min(1, m / DIFF_MM); return [0.97 - 0.12 * t, 0.62 - 0.44 * t, 0.04 + 0.09 * t]; }   // 주황 → 빨강
  function diffObj() {
    var THREE = window.THREE, k = S.diffX, seg = [], col = [];
    T.res.pairs.forEach(function (q) {
      var a = q[0], b = q[1], c = diffRGB(q[2]);
      seg.push(a[0], a[1], a[2], a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1]), a[2] + k * (b[2] - a[2]));
      col.push(c[0], c[1], c[2], c[0], c[1], c[2]);
    });
    var g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(seg), 3));
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(col), 3));
    var o = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, depthTest: false, transparent: true, opacity: 0.95 }));
    o.renderOrder = 4;
    return o;
  }
  function setDiffX(k) {
    S.diffX = k;
    if (T && T.res && T.layer.diff) {
      T.group.remove(T.layer.diff); T.layer.diff.geometry.dispose(); T.layer.diff.material.dispose();
      T.layer.diff = diffObj(); T.group.add(T.layer.diff); applyLayers();
    }
    rr();
  }
  function parseT(txt) {                  // T_part_<부품>.txt — '#' 줄 빼고 4×4
    var rows = String(txt || '').split('\n').filter(function (l) { return l.trim() && l.trim()[0] !== '#'; })
      .map(function (l) { return l.trim().split(/\s+/).map(Number); });
    return rows.length === 4 && rows.every(function (r) { return r.length === 4 && r.every(isFinite); }) ? rows : null;
  }
  function shortZone(z) { return String(z).replace(/^AG_/, '').replace(/_ASM$/, ''); }
  function resCad(name, v, zones) {
    var cad = v.cad || {}, ex = (cad.excluded || []).join(','), key = (cad.mesh || '') + '|' + ex;
    var done = function (msg, kp) {
      if (S.view && S.view.key === 'res:' + name) { S.view.cadMsg = msg; if (kp && kp.length) S.view.kpis = (S.view.kpis || []).concat(kp); rr(); }
    };
    if (!cad.mesh) return done('이 결과에는 CAD 메시 정보가 없어 설계 · 실물 부품을 그릴 수 없어요');
    var meshP = MESHC[key] ? Promise.resolve(MESHC[key]) : fetch('/api/cad_mesh?mesh=' + enc(cad.mesh) + '&exclude=' + enc(ex), { cache: 'no-store' }).then(function (r) {
      if (!r.ok) throw new Error('CAD 메시 ' + r.status);
      return r.arrayBuffer();
    }).then(function (buf) { MESHC = {}; MESHC[key] = parseMesh(buf); return MESHC[key]; });
    var tpP = Promise.all(zones.map(function (z) {
      return fetch('/out/' + enc(name) + '/' + enc('T_part_' + z + '.txt'), { cache: 'no-store' }).then(function (r) { return r.ok ? r.text() : ''; })
        .then(function (t) { return [z, parseT(t)]; }).catch(function () { return [z, null]; });
    }));
    Promise.all([meshP, tpP]).then(function (res) {
      if (S.want !== 'res:' + name || !T || !T.res) return;
      frLights();
      var THREE = window.THREE, TP = {}, kp = [], miss = [];
      res[1].forEach(function (x) { if (x[1]) TP[x[0]] = x[1]; else miss.push(shortZone(x[0])); });
      var mat = function (c, o) { return new THREE.MeshLambertMaterial({ color: c, transparent: true, opacity: o, depthWrite: false, side: THREE.DoubleSide }); };
      var G = { cad: new THREE.Group(), act: new THREE.Group(), jig: new THREE.Group() };
      res[0].forEach(function (z) {
        var part = zones.indexOf(z.name) >= 0;
        if (!part && z.name !== 'JIG') return;
        var geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(z.pos, 3)); geo.setIndex(new THREE.BufferAttribute(z.idx, 1)); geo.computeVertexNormals();
        if (!part) { G.jig.add(new THREE.Mesh(geo, mat(0xA0A8B4, 0.22))); return; }
        G.cad.add(new THREE.Mesh(geo, mat(0x8A94A3, 0.45)));
        var M = TP[z.name];
        if (!M) return;
        var m = new THREE.Mesh(geo.clone(), mat(0x12B76A, 0.45));
        m.matrixAutoUpdate = false;
        m.matrix.set(M[0][0], M[0][1], M[0][2], M[0][3], M[1][0], M[1][1], M[1][2], M[1][3], M[2][0], M[2][1], M[2][2], M[2][3], 0, 0, 0, 1);
        G.act.add(m);
        var c = [0, 0, 0], np = z.pos.length / 3;            // 부품 중심(정점 평균)이 옮겨진 거리 · 회전각
        for (var i = 0; i < np; i++) { c[0] += z.pos[3 * i]; c[1] += z.pos[3 * i + 1]; c[2] += z.pos[3 * i + 2]; }
        c = c.map(function (x) { return x / np; });
        var d = [0, 1, 2].map(function (r) { return M[r][0] * c[0] + M[r][1] * c[1] + M[r][2] * c[2] + M[r][3] - c[r]; });
        var ang = Math.acos(Math.max(-1, Math.min(1, (M[0][0] + M[1][1] + M[2][2] - 1) / 2))) * 180 / Math.PI;
        kp.push({ k: '실물 위치 · ' + shortZone(z.name), v: '중심 이동 ' + num(Math.hypot(d[0], d[1], d[2]), 2) + ' mm (x ' + num(d[0], 2) + ' · y ' + num(d[1], 2) + ' · z ' + num(d[2], 2) + ') · 회전 ' + num(ang, 2) + '°' });
      });
      ['cad', 'act', 'jig'].forEach(function (k) { G[k].userData.own = true; T.layer[k] = G[k]; T.group.add(G[k]); });
      applyLayers();
      done(miss.length ? '실물 위치 파일(T_part)이 없는 부품: ' + miss.join(', ') : '', kp);
    }).catch(function (e) { done('CAD 부품을 못 불러왔어요 · ' + e.message); });
  }
  function layerRows(h) {
    var v = S.view && S.view.kind === 'res' ? S.view : null;
    var lab = function (t, sub) {
      return h('span', { style: 'display:inline-flex;flex-direction:column;min-width:58px;' }, [
        h('b', { style: 'font-size:14px;' }, t), h('span', { style: 'font-size:11px;color:' + COL.sub + ';' }, sub)]);
    };
    var row = function (kids) { return h('div', { style: 'display:flex;flex-wrap:wrap;align-items:center;gap:8px 18px;' }, kids); };
    return h('div', { style: 'display:flex;flex-direction:column;gap:10px;padding:12px 14px;border-radius:12px;background:#F7F9FC;border:1px solid #E8ECF1;' }, [
      row([lab('설계', 'CAD · 원래'), chk(h, 'p0', '설계 경로 (토출 구간)', '#6B7585'), chk(h, 'cad', 'CAD 부품 (설계 위치)', '#8A94A3'), chk(h, 'jig', '지그 CAD', '#C3CAD4')]),
      row([lab('실제', '촬영 · 정합'), chk(h, 'scan', '실측 점'),
        C.xseg(h, [{ id: 'dev', t: 'CAD 와 차이 색' }, { id: 'plain', t: '단색' }], S.scanCol, function (id) { S.scanCol = id; scanColors(); draw(); rr(); }, !S.layers.scan),
        chk(h, 'act', '실물 부품 위치 (정합이 찾은 자세)', '#12B76A'), chk(h, 'p', '보정 경로 (토출 구간)', COL.blue)]),
      row([lab('차이', '실제 − 설계'), chk(h, 'diff', '경로 차이 선 (설계 → 보정)', '#F79009'),
        C.xseg(h, [{ id: 1, t: '×1' }, { id: 10, t: '×10' }, { id: 30, t: '×30' }], S.diffX, setDiffX, !S.layers.diff),
        h('span', { style: 'font-size:13px;color:' + COL.sub + ';' }, '선 길이만 늘려 보여요 · 색은 실제 크기')]),
      v && v.cadMsg ? h('div', { style: 'font-size:13px;color:' + (/못|없/.test(v.cadMsg) ? COL.bad : COL.sub) + ';' }, v.cadMsg) : null,
    ]);
  }

  function showPcd(path, title) {
    if (!path) return;
    var key = 'pcd:' + path;
    if (S.want === key && !S.err && (S.loading || (S.view && S.view.key === key))) return;
    startLoad(key, title || base(path), 'pcd', function () {
      return fetch('/api/scan_points?f=' + enc(path), { cache: 'no-store' }).then(function (r) {
        if (!r.ok) return r.json().catch(function () { return {}; }).then(function (j) { throw new Error(j.error || r.statusText); });
        return r.arrayBuffer();
      }).then(function (buf) {
        if (S.want !== key) return S.view;
        clearGroup();
        var hd = new Uint32Array(buf, 0, 2), total = hd[0], n = hd[1], src = new Float32Array(buf, 8, n * 3);
        var zs = new Float32Array(n);
        for (var i = 0; i < n; i++) zs[i] = src[3 * i + 2];
        var so = Float32Array.from(zs).sort(), zlo = so[Math.floor(n * 0.02)] || 0, zhi = so[Math.floor(n * 0.98)] || 1;
        var pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
        var lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
        for (var j = 0; j < n; j++) {          // 카메라 좌표 (x 오른쪽, y 아래, z 앞) → 화면 (x, −y, −z): 처음 시점이 카메라에서 본 모습
          var x = src[3 * j], y = -src[3 * j + 1], z = -src[3 * j + 2];
          pos[3 * j] = x; pos[3 * j + 1] = y; pos[3 * j + 2] = z;
          var c = turbo(1 - (zs[j] - zlo) / Math.max(zhi - zlo, 1e-6));
          col[3 * j] = c[0]; col[3 * j + 1] = c[1]; col[3 * j + 2] = c[2];
          if (zs[j] >= zlo && zs[j] <= zhi) {
            lo[0] = Math.min(lo[0], x); lo[1] = Math.min(lo[1], y); lo[2] = Math.min(lo[2], z);
            hi[0] = Math.max(hi[0], x); hi[1] = Math.max(hi[1], y); hi[2] = Math.max(hi[2], z);
          }
        }
        T.layer.pcd = pointsObj(pos, col, 1.6);
        T.group.add(T.layer.pcd);
        draw();
        frame(lo, hi, [0, 1, 0], [0, 0, 1]);
        return {
          kind: 'pcd', key: key, title: title || base(path), path: path,
          info: '점 ' + total.toLocaleString() + ' 개 중 ' + n.toLocaleString() + ' 개 표시',
          legend: 'depth', zlo: zlo, zhi: zhi,
        };
      });
    });
  }

  // ---------------------------------------------------------------- 그리기
  var SMALL = 'height:34px;padding:0 12px;border-radius:9px;font-size:13px;font-weight:700;font-family:inherit;cursor:pointer;white-space:nowrap;';
  function sbtn(h, label, onClick, on, title) {
    var off = !onClick;
    return h('button', { type: 'button', disabled: off, onClick: onClick, title: title || '',
      style: SMALL + (off ? 'background:#EEF1F5;color:#6B7585;border:1.5px solid #E2E7EE;cursor:not-allowed;'
        : on ? 'background:#1F5FD6;color:#FFFFFF;border:1.5px solid #1F5FD6;' : 'background:#FFFFFF;color:#121722;border:1.5px solid #C9D1DB;') }, label);
  }
  function slink(h, label, href, title) {
    return h('a', { href: href, target: '_blank', rel: 'noopener', title: title || '',
      style: SMALL + 'display:inline-flex;align-items:center;text-decoration:none;background:#FFFFFF;color:' + COL.link + ';border:1.5px solid #D5DBE3;' }, label);
  }
  function stamp(h, sec) {
    var w = when(sec);
    return h('span', { style: 'font-variant-numeric:tabular-nums;white-space:nowrap;' }, [
      h('span', { style: 'color:' + COL.dim + ';margin-right:6px;' }, w[0]), h('b', null, w[1])]);
  }
  function chk(h, k, label, swatch) {
    return h('label', { style: 'display:inline-flex;align-items:center;gap:8px;font-size:14px;cursor:pointer;' }, [
      h('input', { type: 'checkbox', checked: !!S.layers[k], onChange: function (e) { S.layers[k] = e.target.checked; applyLayers(); rr(); },
        style: 'width:18px;height:18px;' }),
      swatch ? h('span', { style: 'width:22px;height:4px;border-radius:2px;background:' + swatch + ';' }) : null, label]);
  }
  function legendBar(h, v) {
    if (!v || !v.legend) return null;
    var grad, lo, mid, hi, cap;
    if (v.legend === 'dev') {
      grad = 'linear-gradient(90deg,rgb(51,115,242),rgb(204,209,217),rgb(242,64,56))'; lo = '−' + DEV_MM; mid = '0'; hi = '+' + DEV_MM + ' mm'; cap = '실측 − CAD';
    } else {
      grad = 'linear-gradient(90deg,' + [1, 0.75, 0.5, 0.25, 0].map(function (t) {
        return 'rgb(' + turbo(t).map(function (x) { return Math.round(x * 255); }).join(',') + ')'; }).join(',') + ')';
      lo = num(v.zlo, 0); mid = ''; hi = num(v.zhi, 0) + ' mm'; cap = '카메라에서 거리';
    }
    return h('div', { style: 'display:flex;flex-direction:column;gap:4px;min-width:200px;' }, [
      h('span', { style: 'font-size:12px;font-weight:600;color:' + COL.sub + ';' }, cap),
      h('span', { style: 'height:8px;border-radius:4px;background:' + grad + ';' }),
      h('span', { style: 'display:flex;justify-content:space-between;font-size:12px;color:' + COL.sub + ';font-variant-numeric:tabular-nums;' },
        [h('span', null, lo), h('span', null, mid), h('span', null, hi)]),
    ]);
  }
  function legendBox(h, v) {
    var bars = [];
    if (v.legend !== 'dev' || (S.layers.scan && S.scanCol === 'dev')) bars.push(legendBar(h, v));
    if (v.kind === 'res' && S.layers.diff && T && T.res && T.res.pairs.length) {
      var g = 'linear-gradient(90deg,' + [0, 0.5, 1].map(function (t) { return 'rgb(' + diffRGB(t * DIFF_MM).map(function (x) { return Math.round(x * 255); }).join(',') + ')'; }).join(',') + ')';
      bars.push(h('div', { style: 'display:flex;flex-direction:column;gap:4px;min-width:200px;' }, [
        h('span', { style: 'font-size:12px;font-weight:600;color:' + COL.sub + ';' }, '경로 차이 (설계 → 보정)' + (S.diffX > 1 ? ' · 선 길이 ×' + S.diffX : '')),
        h('span', { style: 'height:8px;border-radius:4px;background:' + g + ';' }),
        h('span', { style: 'display:flex;justify-content:space-between;font-size:12px;color:' + COL.sub + ';font-variant-numeric:tabular-nums;' },
          [h('span', null, '0'), h('span', null, num(DIFF_MM / 2, 1)), h('span', null, num(DIFF_MM, 1) + ' mm 이상')])]));
    }
    return bars.length ? h('div', { style: BOX + 'left:12px;bottom:12px;display:flex;flex-direction:column;gap:8px;' }, bars) : null;
  }
  var BOX = 'position:absolute;background:rgba(255,255,255,0.92);border:1px solid #E2E7EE;border-radius:12px;padding:8px 12px;font-size:13px;color:#121722;';
  function viewer(h, emptyText) {
    var v = S.view, has = !!(v && !S.loading && !S.err && v.info);
    return h('div', { style: 'position:relative;height:480px;border-radius:16px;overflow:hidden;background:#F5F7FA;border:1px solid #E2E7EE;' }, [
      h('div', { ref: hostRef, style: 'position:absolute;inset:0;' }),
      v && v.title ? h('div', { style: BOX + 'top:12px;left:12px;max-width:calc(100% - 24px);pointer-events:none;' }, [
        h('div', { style: 'font-weight:700;font-size:14px;overflow-wrap:anywhere;' }, v.title),
        has ? h('div', { style: 'color:' + COL.sub + ';margin-top:2px;' }, v.info) : null]) : null,
      S.loading || S.err || !v ? h('div', { style: 'position:absolute;inset:0;display:flex;align-items:center;justify-content:center;padding:24px;text-align:center;' +
        'font-size:15px;font-weight:600;color:' + (S.err ? COL.bad : COL.sub) + ';pointer-events:none;' },
        S.err ? '못 불러왔어요 · ' + S.err : S.loading || emptyText) : null,
      has && v.legend ? legendBox(h, v) : null,
      has ? h('div', { style: 'position:absolute;right:12px;bottom:12px;display:flex;align-items:center;gap:8px;' }, [
        h('span', { style: BOX + 'position:static;color:' + COL.sub + ';' }, '왼쪽 끌기 회전 · 오른쪽 끌기 이동 · 휠 마우스 쪽 확대 · 두 번 클릭 = 회전 중심'),
        v.kind === 'fr5' ? sbtn(h, '노즐 가까이', frTool, false, '디스펜서 · 노즐 끝 가까이') : null,
        sbtn(h, '처음 보기', goHome, false, '처음 시점으로')]) : null,
    ]);
  }
  function pcdViewer(h) {                 // 촬영 PCD · 토출 기록 탭: PCD 를 고르면 목록 위에 3D 칸 (닫기)
    if (!(S.view && S.view.kind === 'pcd')) return null;
    return h('div', { style: 'display:flex;flex-direction:column;gap:8px;' }, [
      viewer(h, ''),
      h('div', { style: 'display:flex;justify-content:flex-end;' }, sbtn(h, '3D 닫기', closeView, false))]);
  }
  function closeView() { S.want = ''; S.view = null; S.err = ''; S.loading = ''; clearGroup(); draw(); rr(); }
  function kpiRow(h, v) {
    if (!v || !v.kpis || S.loading || S.err) return null;
    return h('div', { style: 'display:flex;flex-wrap:wrap;gap:8px;' }, v.kpis.map(function (k) {
      return h('span', { style: 'display:inline-flex;align-items:baseline;gap:8px;padding:8px 12px;border-radius:10px;background:#F5F7FA;border:1px solid #E2E7EE;font-size:13px;' }, [
        h('span', { style: 'color:' + COL.sub + ';' }, k.k),
        h('b', { style: 'font-size:15px;font-variant-numeric:tabular-nums;color:' + (k.tone === 'bad' ? COL.bad : k.tone === 'ok' ? COL.ok : COL.tx) + ';' }, k.v)]);
    }));
  }
  function pager(h, key, total) {
    var p = S.page[key], last = Math.max(0, Math.ceil(total / PER) - 1);
    if (total <= PER) return null;
    return h('div', { style: 'display:flex;align-items:center;justify-content:flex-end;gap:8px;padding-top:10px;font-size:13px;color:' + COL.sub + ';' }, [
      h('span', { style: 'font-variant-numeric:tabular-nums;' }, (p * PER + 1) + '–' + Math.min(total, (p + 1) * PER) + ' / ' + total),
      sbtn(h, '이전', p > 0 ? function () { S.page[key] = p - 1; rr(); } : null, false),
      sbtn(h, '다음', p < last ? function () { S.page[key] = p + 1; rr(); } : null, false),
    ]);
  }
  var ROW = 'display:grid;align-items:center;gap:12px;min-height:48px;padding:6px 8px;border-top:1px solid #EEF1F5;font-size:14px;';
  var HEAD = 'display:grid;align-items:end;gap:12px;padding:0 8px 8px;font-size:13px;font-weight:600;color:#5B6573;';

  function resLabel(r) {
    var p = String(r.name).split('__'), path = (p[1] || '').replace(/^bonding_path\d+[a-z_]*-/, '');
    // 결과 폴더 꼬리 → 정합 모드 이름 (11-05 부터 __precise · __swift, 그 전 __c8 · __bend)
    return p[0] + ' · ' + path + ' · ' + (p[2] === 'c8' || p[2] === 'precise' ? 'Precise' : 'Swift') + (r.failed ? ' · 실패' : '');
  }
  function resTab(h) {
    var list = S.results || [];
    if (S.autoRes && C.last && S.res !== C.last) S.res = C.last;
    if (!S.res && list.length) S.res = list[0].name;
    if (S.res && !(S.view && S.view.key === 'res:' + S.res) && S.want !== 'res:' + S.res) { var r0 = S.res; later(function () { showResult(r0); }); }
    var opts = list.slice(0, 80).map(function (r) { return h('option', { value: r.name }, resLabel(r)); });
    if (S.res && !list.slice(0, 80).some(function (r) { return r.name === S.res; })) opts.unshift(h('option', { value: S.res }, S.res));
    var v = S.view && S.view.kind === 'res' ? S.view : null;
    return [
      h('div', { style: 'display:flex;flex-wrap:wrap;align-items:center;gap:10px;' }, [
        h('span', { style: 'font-size:15px;font-weight:700;min-width:120px;' }, '정합 결과'),
        h('select', { value: S.res, onChange: function (e) { S.res = e.target.value; S.autoRes = false; showResult(S.res); },
          style: 'min-width:280px;max-width:100%;height:42px;padding:0 12px;border-radius:10px;border:1.5px solid #C3CCD7;background:#FFFFFF;font-size:15px;font-family:inherit;color:#121722;' }, opts),
        C.xbtn(C.h, '마지막 작업', function () { S.autoRes = true; if (C.last) { S.res = C.last; showResult(S.res); } rr(); }, 'secondary', !C.last,
          C.last ? '마지막 작업의 정합 결과 (' + C.last + ')' : '아직 마지막 작업 결과가 없어요'),
        C.xbtn(C.h, '목록 새로 고침', function () { loadLists(); }, 'secondary', S.listBusy),
      ]),
      layerRows(h),
      viewer(h, list.length ? '정합 결과를 고르면 여기 3D 로 보여요' : S.listBusy ? '목록을 불러오는 중…' : '아직 정합 결과가 없어요'),
      kpiRow(h, v),
      v && !S.loading && !S.err ? h('div', { style: 'font-size:13px;color:' + COL.sub + ';line-height:1.5;' },
        '실측 점 색 = 실측 표면 − CAD 설계 면 (파랑 아래 · 빨강 위 · 어두운 회색 = 값 없음) · 실물 부품 위치 = 정합이 찾은 실제 부품 자세 (결과 폴더 T_part — 설계 CAD 와 겹쳐 보면 얼마나 옮겨져 있는지) · 경로 차이 = 같은 경로점이 설계에서 보정으로 옮겨진 양') : null,
      v && v.notes && v.notes.length && !S.loading ? h('div', { style: 'display:flex;flex-direction:column;gap:4px;font-size:13px;color:' + COL.sub + ';line-height:1.5;' },
        v.notes.map(function (t) { return h('div', null, '· ' + t); })) : null,
    ];
  }
  function scanTab(h) {
    var list = S.scans || [], p = S.page.scan, rows = list.slice(p * PER, (p + 1) * PER);
    var cur = S.view && S.view.kind === 'pcd' ? S.view.path || '' : '';
    var cols = 'grid-template-columns:150px minmax(0,1fr) 120px 80px 100px;';     // 마지막 칸 고정 — 줄마다 따로인 grid 라 머리줄과 맞추려고
    return [
      pcdViewer(h),
      h('div', null, [
        h('div', { style: HEAD + cols }, [h('span', null, '촬영 시각'), h('span', null, '스캔'), h('span', null, '점 수'), h('span', null, '크기'), h('span', null, '')]),
        rows.length ? rows.map(function (s) {
          var on = cur === s.path;
          return h('div', { key: s.path, style: ROW + cols + (on ? 'background:#F0F5FF;' : '') }, [
            stamp(h, s.time),
            h('span', { style: 'overflow-wrap:anywhere;font-weight:600;' }, String(s.name).replace(/\.pcd$/, '')),
            h('span', { style: 'font-variant-numeric:tabular-nums;' }, Number(s.points || 0).toLocaleString()),
            h('span', { style: 'font-variant-numeric:tabular-nums;color:' + COL.sub + ';' }, num(s.mb, 1) + ' MB'),
            h('span', { style: 'display:flex;gap:6px;justify-content:flex-end;' }, [
              sbtn(h, '3D 보기', function () { showPcd(s.path, String(s.name).replace(/\.pcd$/, '')); }, on)]),
          ]);
        }) : h('div', { style: ROW + 'color:' + COL.sub + ';' }, S.listBusy ? '불러오는 중…' : S.listErr ? '못 읽었어요 · ' + S.listErr : '촬영한 스캔이 없어요'),
        pager(h, 'scan', list.length),
      ]),
    ];
  }
  function p95(s) {                       // 토출 기록의 error_mm: {n, mean, p95_abs, max_abs} (옛 기록은 파이썬 글자로 남은 것도)
    if (s && typeof s === 'object') return s.p95_abs != null ? Number(s.p95_abs) : null;
    var m = /'p95_abs':\s*([\d.eE+-]+)/.exec(String(s || ''));
    return m ? Number(m[1]) : null;
  }
  function runState(r) {
    if (r.state === 'running') return { t: '진행 중', c: COL.blue };
    if (r.status === 'SUCCEEDED') return { t: '완료', c: COL.ok };
    if (r.status === 'CHECKED') return { t: '검사만', c: COL.sub };
    return { t: r.status && r.status !== 'None' ? (/ABORT|STOP|CANCEL|INTERRUPT/.test(r.status) ? '중단' : '실패') : r.state || '–', c: COL.bad, tip: r.status };
  }
  // 토출 기록: 거르기(기간 · 노즐 · 토출한 것만) · 고르기 · 내려받기 — 옛 «기록» 화면의 ZIP · 표 CSV 와 같은 /api/export (11-04 사용자 «고른 데이터를 한 번에 뽑게»)
  var SELECT = 'height:42px;padding:0 12px;border-radius:10px;border:1.5px solid #C3CCD7;background:#FFFFFF;font-size:15px;font-family:inherit;color:#121722;';
  function dayKey(sec) { var d = new Date(Number(sec) * 1000); return d.getFullYear() + '-' + pad(d.getMonth() + 1) + '-' + pad(d.getDate()); }
  function isDisp(r) { return r.dispense === 'True' || r.dispense === true; }
  function runsShown() {
    var now = Date.now() / 1000, today = dayKey(now), yest = dayKey(now - 86400), f = S.rf;
    return (S.runs || []).filter(function (r) {
      var t = Number(r.started);
      return (f.per === 'all' || (f.per === 'today' ? dayKey(t) === today : f.per === 'yest' ? dayKey(t) === yest : t > now - 7 * 86400)) &&
        (!f.noz || (r.nozzle || '') === f.noz) && (!f.disp || isDisp(r));
    });
  }
  function selIds() { return Object.keys(S.sel).filter(function (k) { return S.sel[k]; }); }
  function exportRuns(csvOnly) {
    var ids = selIds();
    if (!ids.length || S.exp) return;
    var q = 'ids=' + enc(ids.join(',')) + (S.rf.pcd && !csvOnly ? '&pcd=1' : '');
    if (csvOnly) { location.href = '/api/export?only=csv&' + q; return; }     // 첨부 파일로 와서 이 화면은 그대로
    S.exp = '크기를 재는 중…'; rr();
    getJSON('/api/export?check=1&' + q).then(function (c) {
      S.exp = ''; rr();
      if (!window.confirm('토출 기록 ' + c.n + '개를 ZIP 으로 내려받을까요? (약 ' + c.mb + ' MB)\n\n표(runs.csv) + 실행마다 승인 · label YAML(속도·TCP) · 실행 결과 · 기록 · 2D 사진 ' + c.image2d + '장' +
        (S.rf.pcd ? ' · 스캔 PCD ' + c.scan + '개' : '') + '\nZIP 을 만드는 데 잠깐 걸릴 수 있어요. 이 PC 의 Chromium 으로 받으면 시스템 디스크의 다운로드 폴더에 저장돼요.')) return;
      location.href = '/api/export?' + q;
    }).catch(function (e) { S.exp = ''; rr(); window.alert('내려받기를 준비하지 못했어요 · ' + e.message); });
  }
  function cbox(h, on, onChange, title) {
    return h('input', { type: 'checkbox', checked: !!on, onChange: onChange, title: title || '', style: 'width:18px;height:18px;margin:0;cursor:pointer;' });
  }
  function runTab(h) {
    var all = S.runs || [], list = runsShown(), last = Math.max(0, Math.ceil(list.length / PER) - 1);
    if (S.page.run > last) S.page.run = last;
    var p = S.page.run, rows = list.slice(p * PER, (p + 1) * PER);
    var cur = S.view && S.view.kind === 'pcd' ? S.view.path || '' : '';
    var nsel = selIds().length, allOn = list.length > 0 && list.every(function (r) { return S.sel[r.rid]; });
    var nozs = all.map(function (r) { return r.nozzle; }).filter(function (n, k, a) { return n && a.indexOf(n) === k; }).sort();
    var cols = 'grid-template-columns:24px 150px 100px 72px 70px minmax(0,1fr) 90px 240px;';
    var setF = function (k, v) { S.rf[k] = v; S.page.run = 0; rr(); };
    return [
      pcdViewer(h),
      h('div', { style: 'display:flex;flex-wrap:wrap;align-items:center;gap:10px;' }, [
        C.xseg(h, [{ id: 'today', t: '오늘' }, { id: 'yest', t: '어제' }, { id: '7d', t: '최근 7일' }, { id: 'all', t: '전체 기간' }], S.rf.per, function (id) { setF('per', id); }, false),
        h('select', { value: S.rf.noz, onChange: function (e) { setF('noz', e.target.value); }, title: '노즐로 거르기', style: SELECT },
          [h('option', { value: '' }, '노즐 전체')].concat(nozs.map(function (n) { return h('option', { value: n }, n); }))),
        h('label', { style: 'display:inline-flex;align-items:center;gap:8px;font-size:14px;cursor:pointer;', title: '디스펜서를 끈 실행(경로만)은 숨겨요' },
          [cbox(h, S.rf.disp, function (e) { setF('disp', e.target.checked); }), '토출한 것만']),
        h('span', { style: 'flex:1;' }),
        h('span', { style: 'font-size:13px;color:' + COL.sub + ';font-variant-numeric:tabular-nums;' }, all.length ? list.length + ' / ' + all.length + '개 · 새것부터' : ''),
        C.xbtn(C.h, '목록 새로 고침', function () { loadRuns(); }, 'secondary', S.runBusy),
      ]),
      h('div', null, [
        h('div', { style: HEAD + cols }, [
          list.length ? cbox(h, allOn, function (e) { var on = e.target.checked; list.forEach(function (r) { if (on) S.sel[r.rid] = true; else delete S.sel[r.rid]; }); rr(); },
            '보이는 것 모두 고르기 / 풀기') : h('span', null, ''),
          h('span', null, '실행 시각'), h('span', null, '부품'), h('span', null, '정합'), h('span', null, '상태'), h('span', null, '압력 · 노즐'),
          h('span', null, '오차 p95'), h('span', null, '')]),
        rows.length ? rows.map(function (r) {
          var st = runState(r), e = p95(r.error_mm), disp = isDisp(r), picked = !!S.sel[r.rid];
          var scan = r.has_scan === 'True' || r.has_scan === true, img = r.has_image2d === 'True' || r.has_image2d === true;
          var on = scan && cur === r.scan;
          return h('div', { key: r.rid || r.id, style: ROW + cols + (on ? 'background:#F0F5FF;' : picked ? 'background:#F7FAFF;' : '') }, [
            cbox(h, picked, function (ev) { if (ev.target.checked) S.sel[r.rid] = true; else delete S.sel[r.rid]; rr(); }, '내려받기에 넣기'),
            stamp(h, r.started),
            h('span', { style: 'font-weight:600;' }, PART[r.part] || ('path' + r.part)),
            h('span', { style: 'color:' + COL.sub + ';' }, r.align || '–'),
            h('span', { style: 'font-weight:700;color:' + st.c + ';', title: st.tip || '' }, st.t),
            h('span', { style: 'color:' + (disp ? COL.tx : COL.sub) + ';' }, disp ? num(r.pressure, 0) + ' ' + (r.pressure_unit || 'kPa') + ' · ' + (r.nozzle || '–') : '토출 없음'),
            h('span', { style: 'font-variant-numeric:tabular-nums;' }, e == null ? '–' : e.toFixed(2) + ' mm'),
            h('span', { style: 'display:flex;flex-wrap:wrap;gap:6px;justify-content:flex-end;' }, [
              r.result && r.result !== 'None' ? sbtn(h, '정합 3D', function () { S.tab = 'res'; S.res = r.result; S.autoRes = false; showResult(r.result); }) : null,
              scan ? sbtn(h, 'PCD 3D', function () { showPcd(r.scan, base(r.scan).replace(/\.pcd$/, '') + ' · ' + (PART[r.part] || '')); }, on) : null,
              img ? slink(h, '2D ↗', '/api/image2d?f=' + enc(r.image2d), '촬영 때 같이 찍은 2D 컬러 사진') : null,
            ]),
          ]);
        }) : h('div', { style: ROW + 'color:' + COL.sub + ';' }, S.runBusy ? '불러오는 중…' : S.runErr ? '못 읽었어요 · ' + S.runErr :
          all.length ? '이 조건에 맞는 실행이 없어요' : '토출 기록이 없어요 — 로봇 실행마다 남아요'),
        pager(h, 'run', list.length),
      ]),
      h('div', { style: 'display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:12px 14px;border-radius:12px;background:#F5F7FA;border:1px solid #E2E7EE;' }, [
        h('span', { style: 'font-size:14px;font-weight:700;' }, nsel ? nsel + '개 고름' : '내려받을 실행을 왼쪽 칸에서 고르세요'),
        nsel ? sbtn(h, '선택 해제', function () { S.sel = {}; rr(); }) : null,
        h('span', { style: 'flex:1;' }),
        h('label', { style: 'display:inline-flex;align-items:center;gap:8px;font-size:14px;cursor:pointer;', title: 'ZIP 에 3D 스캔 PCD 도 (장마다 약 10~90 MB — 많이 고르면 커요)' },
          [cbox(h, S.rf.pcd, function (e) { S.rf.pcd = e.target.checked; rr(); }), '3D 스캔 PCD 포함']),
        C.xbtn(C.h, '표만 CSV', function () { exportRuns(true); }, 'secondary', !nsel, '고른 실행의 표만 (엑셀용 CSV)'),
        C.xbtn(C.h, S.exp || '고른 것 ZIP 내려받기', function () { exportRuns(false); }, 'primary', !nsel || !!S.exp,
          '표(runs.csv) + 실행마다 승인 · label YAML · 실행 결과 · 기록 · 2D 사진 (· 스캔 PCD)'),
      ]),
    ];
  }

  // ---------------------------------------------------------------- FR5 관절 3D (옛 «FR5» 화면의 3D 를 이 화면 모양으로)
  //   /api/fr5/model (fairino5_v6.urdf + 디스펜서) + /fr5/mesh/<링크>.STL (이진 STL, 미터) 를 URDF 사슬 그대로 — 관절마다 [원점 xyz·rpy → 축 회전] 아래 자식 링크.
  //   주황 반투명 = 홈(init_set) 자세, 빨간 점·화살표 = 노즐 끝(TCP)·토출 방향(+z), 지그 = 경로 CSV 의 «로봇 = R·CAD + t» 로 놓은 지그 CAD 메시 (/api/cad_mesh).
  //   관절값(/api/fr5/joints)은 이 탭을 보는 동안 0.1초마다 — 끊기면 마지막 자세를 회색으로. Z 가 위, 미터.
  var FR = { model: null, root: null, robot: null, ghost: null, js: null, fresh: false, err: '', jig: '', timer: null, drawnAt: 0, loading: false };
  var FR_BODY = 0x8D99AB, FR_STALE = 0xC3CAD4, FR_HOME = 0xF79009, FR_TCP = 0xD92D20;
  var JIGCOL = { JIG: [0x6B7585, 0.35], AG_COVER_REAR: [0x1F5FD6, 0.35], AG_TEMPLE_LOWER_LEFT: [0x1F5FD6, 0.35], AG_TEMPLE_LOWER_RIGHT: [0x1F5FD6, 0.35] };
  function deg(r) { return r * 180 / Math.PI; }
  function parseSTL(buf) {
    var THREE = window.THREE, dv = new DataView(buf), n = dv.getUint32(80, true), pos = new Float32Array(n * 9);
    for (var i = 0; i < n; i++) {
      var o = 84 + i * 50 + 12;
      for (var k = 0; k < 9; k++) pos[i * 9 + k] = dv.getFloat32(o + k * 4, true);
    }
    var g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.computeVertexNormals();
    return g;
  }
  function parseMesh(buf) {               // /api/cad_mesh: uint32 머리 길이 | 머리 JSON | 단위마다 float32 정점 · uint32 삼각형
    var hl = new DataView(buf).getUint32(0, true), hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl))), b0 = 4 + hl;
    return hdr.zones.map(function (z) { return { name: z.name, pos: new Float32Array(buf, b0 + z.pos_off, z.nv * 3), idx: new Uint32Array(buf, b0 + z.idx_off, z.nt * 3) }; });
  }
  function frArm() { return FR.model.joints.filter(function (j) { return j.type !== 'fixed'; }); }
  function frBuild(geoms, ghost) {
    var THREE = window.THREE, M = FR.model, root = new THREE.Group(), byLink = {}, joints = {}, mats = [], cache = {};
    var matOf = function (rgb) {
      var c = ghost ? FR_HOME : rgb ? new THREE.Color(rgb[0], rgb[1], rgb[2]).getHex() : FR_BODY, k = String(c);
      if (!cache[k]) {
        cache[k] = new THREE.MeshLambertMaterial({ color: c, transparent: !!ghost, opacity: ghost ? 0.22 : 1, depthWrite: !ghost });
        cache[k].userData.base = c; mats.push(cache[k]);
      }
      return cache[k];
    };
    var geomOf = function (v) {
      if (v.type === 'mesh') return geoms[v.mesh] || null;
      if (v.type === 'box') return new THREE.BoxGeometry(v.size[0], v.size[1], v.size[2]);
      if (v.type === 'cylinder') return new THREE.CylinderGeometry(v.radius, v.radius, v.length, 24).rotateX(Math.PI / 2);   // three 원기둥 축 y → URDF z
      if (v.type === 'sphere') return new THREE.SphereGeometry(v.radius, 16, 12);
      return null;
    };
    M.links.forEach(function (l) {
      var g = new THREE.Group();
      (l.visuals || []).forEach(function (v) {
        var geo = geomOf(v);
        if (!geo) return;
        var m = new THREE.Mesh(geo, matOf(v.color));
        m.position.fromArray(v.xyz); m.rotation.set(v.rpy[0], v.rpy[1], v.rpy[2], 'ZYX');
        g.add(m);
      });
      byLink[l.name] = g;
    });
    var child = {};
    M.joints.forEach(function (j) { child[j.child] = 1; });
    M.links.filter(function (l) { return !child[l.name]; }).forEach(function (l) { root.add(byLink[l.name]); });
    M.joints.forEach(function (j) {
      var org = new THREE.Group();
      org.position.fromArray(j.xyz); org.rotation.set(j.rpy[0], j.rpy[1], j.rpy[2], 'ZYX');   // URDF rpy = Rz·Ry·Rx
      var rot = new THREE.Group();
      org.add(rot); rot.add(byLink[j.child]);
      (byLink[j.parent] || root).add(org);
      if (j.type !== 'fixed') joints[j.name] = { obj: rot, axis: new THREE.Vector3().fromArray(j.axis).normalize() };
      if (M.nozzle && M.tcp && j.parent === M.nozzle && j.child === M.tcp) {       // 니들: 노즐 캡 끝 → TCP
        var d = new THREE.Vector3().fromArray(j.xyz), len = d.length();
        if (len > 1e-4) {
          var nd = new THREE.Mesh(new THREE.CylinderGeometry(0.00036, 0.00036, len, 12), matOf(ghost ? null : [0.55, 0.57, 0.62]));
          nd.position.copy(d.clone().multiplyScalar(0.5));
          nd.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize());
          byLink[j.parent].add(nd);
        }
      }
    });
    var tcp = M.tcp && byLink[M.tcp] ? byLink[M.tcp] : null;
    if (tcp && !ghost) {
      tcp.add(new THREE.Mesh(new THREE.SphereGeometry(0.0022, 16, 12), new THREE.MeshBasicMaterial({ color: FR_TCP })));
      tcp.add(new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 0, 0), 0.03, FR_TCP, 0.008, 0.004));
    }
    return { root: root, joints: joints, mats: mats, tcp: tcp };
  }
  function frPose(r, q) {
    if (!r) return;
    frArm().forEach(function (j, i) { var o = r.joints[j.name]; if (o && typeof q[i] === 'number') o.obj.quaternion.setFromAxisAngle(o.axis, q[i]); });
  }
  function frTint(r, stale) { if (r) r.mats.forEach(function (m) { m.color.setHex(stale ? FR_STALE : m.userData.base); }); }
  function frJig(g) {
    var THREE = window.THREE, J = FR.model.jig;
    if (!J) { FR.jig = '지그: 로봇 경로 CSV 나 지그 메시를 못 찾아 안 그렸어요'; return Promise.resolve(); }
    return fetch('/api/cad_mesh?mesh=' + enc(J.mesh) + '&exclude=' + enc((J.exclude || []).join(',')), { cache: 'no-store' }).then(function (r) {
      if (!r.ok) throw new Error(r.statusText || String(r.status));
      return r.arrayBuffer();
    }).then(function (buf) {
      var jg = new THREE.Group(), R = J.R, t = J.t;
      jg.matrixAutoUpdate = false;                                    // 로봇 m = (R·CAD + t) mm / 1000
      jg.matrix.set(R[0][0] / 1000, R[0][1] / 1000, R[0][2] / 1000, t[0] / 1000, R[1][0] / 1000, R[1][1] / 1000, R[1][2] / 1000, t[1] / 1000,
        R[2][0] / 1000, R[2][1] / 1000, R[2][2] / 1000, t[2] / 1000, 0, 0, 0, 1);
      parseMesh(buf).forEach(function (z) {
        var geo = new THREE.BufferGeometry(), c = JIGCOL[z.name] || [0x7A5AF8, 0.3];
        geo.setAttribute('position', new THREE.BufferAttribute(z.pos, 3)); geo.setIndex(new THREE.BufferAttribute(z.idx, 1)); geo.computeVertexNormals();
        jg.add(new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ color: c[0], transparent: true, opacity: c[1], depthWrite: false, side: THREE.DoubleSide })));
      });
      g.add(jg);
      FR.jig = '지그: 경로 CSV 기준 위치 (' + (J.source || '') + ')';
    }).catch(function (e) { FR.jig = '지그 메시를 못 불러왔어요 · ' + e.message; });
  }
  function frLoad() {
    var THREE = window.THREE;
    return getJSON('/api/fr5/model').then(function (m) {
      FR.model = m;
      var names = [];
      m.links.forEach(function (l) { (l.visuals || []).forEach(function (v) { if (v.mesh && names.indexOf(v.mesh) < 0) names.push(v.mesh); }); });
      var geoms = {};
      return Promise.all(names.map(function (n) {
        return fetch('/fr5/mesh/' + enc(n), { cache: 'no-store' }).then(function (r) {
          if (!r.ok) throw new Error(n + ' 를 못 읽었어요 (' + r.status + ')');
          return r.arrayBuffer();
        }).then(function (b) { geoms[n] = parseSTL(b); });
      })).then(function () {
        var g = new THREE.Group();
        var grid = new THREE.GridHelper(2, 20, 0xC9D1DB, 0xE2E7EE); grid.rotation.x = Math.PI / 2; g.add(grid);
        g.add(new THREE.AxesHelper(0.15));
        FR.robot = frBuild(geoms, false); g.add(FR.robot.root);
        if (m.home) { FR.ghost = frBuild(geoms, true); g.add(FR.ghost.root); frPose(FR.ghost, m.home); }
        frPose(FR.robot, m.home || frArm().map(function () { return 0; }));
        frTint(FR.robot, true);                                         // 관절값을 받기 전에는 회색
        FR.root = g;
        return frJig(g);
      });
    });
  }
  function frLights() {
    if (!T || T.lit) return;
    var THREE = window.THREE, dl = new THREE.DirectionalLight(0xffffff, 0.55);
    T.scene.add(new THREE.HemisphereLight(0xffffff, 0x8A94A3, 0.95));   // 점·선(정합 결과 · PCD)에는 영향 없음
    dl.position.set(1.5, -1, 2.5); T.scene.add(dl);
    T.lit = true;
  }
  function frHome() {
    var THREE = window.THREE;
    T.home = { c: new THREE.Vector3(-0.15, 0, 0.3), up: [0, 0, 1], dir: [1.15, -1.45, 0.65], dist: Math.sqrt(1.15 * 1.15 + 1.45 * 1.45 + 0.65 * 0.65) };
    goHome();
  }
  function frTcp() {
    if (!FR.robot || !FR.robot.tcp) return null;
    FR.robot.root.updateMatrixWorld(true);
    return FR.robot.tcp.getWorldPosition(new window.THREE.Vector3());
  }
  function frTool() {                     // 노즐 가까이 — TCP 위 3 cm 를 보며 약 39 cm 떨어져서 (-y 쪽에서)
    var t = frTcp(), THREE = window.THREE;
    if (!t || !T) return frHome();
    setUp([0, 0, 1]); T.cam.near = 0.005; T.cam.far = 50; T.cam.updateProjectionMatrix();
    T.ctl.target.copy(t).add(new THREE.Vector3(0, 0, 0.03));
    T.cam.position.copy(t).add(new THREE.Vector3(0.05, -0.36, 0.14));
    T.ctl.update(); draw();
  }
  function frQ() {                        // 관절값을 URDF 관절 순서로 (/joint_states 는 j1 j2 j4 … 처럼 섞여 온다)
    var js = FR.js;
    return frArm().map(function (j) {
      var i = js && js.names ? js.names.indexOf(j.name) : -1;
      return { q: i >= 0 ? js.position[i] : null, v: i >= 0 && js.velocity && js.velocity.length > i ? js.velocity[i] : null };
    });
  }
  function frView() {
    var Q = FR.model ? frQ() : [], all = Q.length > 0 && Q.every(function (x) { return typeof x.q === 'number'; });
    var moving = FR.fresh && Q.some(function (x) { return typeof x.v === 'number' && Math.abs(x.v) > 0.002; });   // 0.1 °/s
    var t = all ? frTcp() : null, home = FR.model && FR.model.home, dh = null;
    if (all && home) dh = Math.max.apply(null, Q.map(function (x, k) { return Math.abs(deg(x.q - home[k])); }));
    return { kind: 'fr5', key: 'fr5', title: 'FR5 · 지금 자세',
      info: FR.err ? '관절값을 못 받아요 · ' + FR.err : !FR.js ? '관절값을 기다리는 중 (회색 = 홈 자세)' :
        FR.fresh ? (moving ? '움직이는 중' : '멈춤') + ' · ' + Math.round(1000 * (FR.js.age || 0)) + ' ms 전 값' : '관절값이 끊겼어요 — 마지막 자세 (회색)',
      kpis: all ? [
        { k: 'TCP (노즐 끝) mm', v: t ? [t.x, t.y, t.z].map(function (x) { return (x * 1000).toFixed(1); }).join(', ') : '–' },
        { k: '홈과 차이 (가장 큰 관절)', v: dh == null ? '–' : dh.toFixed(1) + '°', tone: dh != null && dh < 0.5 ? 'ok' : '' },
        { k: '상태', v: FR.fresh ? (moving ? '움직이는 중' : '멈춤') : '관절값 없음', tone: FR.fresh ? '' : 'bad' }] : null };
  }
  function frApply() {
    if (!FR.robot) return;
    var Q = frQ();
    if (Q.every(function (x) { return typeof x.q === 'number'; })) { frPose(FR.robot, Q.map(function (x) { return x.q; })); frTint(FR.robot, !FR.fresh); }
    draw();
  }
  function frStop() { if (FR.timer) clearTimeout(FR.timer); FR.timer = null; }
  function frOn() { return S.tab === 'fr5' && S.want === 'fr5' && !!FR.root && !!(T && T.host && T.host.isConnected); }
  function frPoll() {                     // 이 탭을 보는 동안만 (다른 탭·다른 화면이면 멈추고, 다시 그릴 때 이어 간다)
    frStop();
    if (!frOn()) return;
    FR.timer = -1;
    getJSON('/api/fr5/joints').then(function (d) { FR.js = d.joints || null; FR.fresh = !!d.fresh; FR.err = ''; frApply(); })
      .catch(function (e) { FR.fresh = false; FR.err = e.message; })
      .then(function () {
        var now = Date.now();
        if (now - FR.drawnAt > 500 && frOn()) { FR.drawnAt = now; S.view = frView(); rr(); }      // 글·표는 0.5초마다
        FR.timer = frOn() ? setTimeout(frPoll, 100) : null;
      });
  }
  function frShow() {
    S.want = 'fr5'; S.err = '';
    S.loading = FR.root ? '' : 'FR5 모델 · 지그를 불러오는 중…';
    S.view = { kind: 'fr5', key: 'fr5', title: 'FR5 · 지금 자세' };
    rr();
    if (FR.loading) return;
    FR.loading = true;
    ensureThree().then(function () { initT(); return FR.root ? null : frLoad(); }).then(function () {
      FR.loading = false;
      if (S.want !== 'fr5') return;
      clearGroup(); T.group.add(FR.root); frLights(); frHome(); frApply();
      S.loading = ''; S.view = frView(); rr();
      later(function () { resize(); frPoll(); });
    }).catch(function (e) { FR.loading = false; if (S.want !== 'fr5') return; S.loading = ''; S.err = e.message; rr(); });
  }
  function frTable(h) {
    if (!FR.model) return null;
    var Q = frQ(), home = FR.model.home || [];
    var cols = 'grid-template-columns:60px 110px 90px 90px minmax(160px,1fr);';
    return h('div', null, [
      h('div', { style: HEAD + cols }, [h('span', null, '관절'), h('span', null, '지금 (°)'), h('span', null, '홈 (°)'), h('span', null, '속도 (°/s)'), h('span', null, '범위 안 위치')]),
      frArm().map(function (j, k) {
        var x = Q[k], span = (j.upper - j.lower) || 1, at = function (v) { return Math.max(0, Math.min(100, 100 * (v - j.lower) / span)).toFixed(2) + '%'; };
        return h('div', { key: j.name, style: ROW + cols }, [
          h('b', null, j.name),
          h('span', { style: 'font-variant-numeric:tabular-nums;font-weight:700;color:' + (FR.fresh ? COL.tx : COL.dim) + ';' }, x.q == null ? '–' : deg(x.q).toFixed(2)),
          h('span', { style: 'font-variant-numeric:tabular-nums;color:' + COL.sub + ';' }, home[k] == null ? '–' : deg(home[k]).toFixed(1)),
          h('span', { style: 'font-variant-numeric:tabular-nums;color:' + COL.sub + ';' }, x.v == null ? '–' : deg(x.v).toFixed(1)),
          h('span', { title: deg(j.lower).toFixed(0) + '° ~ ' + deg(j.upper).toFixed(0) + '°',
            style: 'position:relative;height:10px;border-radius:5px;background:#EEF1F5;' }, [
            h('i', { style: 'position:absolute;top:-3px;width:2px;height:16px;background:#C3CAD4;left:' + at(0) + ';' }),
            home[k] == null ? null : h('i', { style: 'position:absolute;top:-3px;width:3px;height:16px;border-radius:2px;background:' + '#F79009' + ';left:' + at(home[k]) + ';' }),
            x.q == null ? null : h('i', { style: 'position:absolute;top:-4px;width:10px;height:18px;margin-left:-5px;border-radius:5px;background:' + (FR.fresh ? COL.blue : COL.dim) + ';left:' + at(x.q) + ';' })]),
        ]);
      }),
    ]);
  }
  function frTab(h) {
    if (!(S.view && S.view.kind === 'fr5') && S.want !== 'fr5') later(frShow);
    else if (FR.root && !FR.timer && !S.loading) later(frPoll);       // 다른 화면에 갔다 오면 이어서
    var v = S.view && S.view.kind === 'fr5' ? S.view : null;
    return [
      viewer(h, 'FR5 모델을 불러오는 중…'),
      kpiRow(h, v),
      frTable(h),
      h('div', { style: 'font-size:13px;color:' + COL.sub + ';line-height:1.5;' }, [
        h('div', null, '· 주황 반투명 = 홈(init_set) 자세 · 빨간 점 = 노즐 끝(TCP), 화살표 = 토출 방향 · 회색 로봇 = 관절값이 끊김'),
        h('div', null, '· ' + (FR.jig || '지그를 불러오는 중…') + ' · 보기만 해요 — 홈 복귀 · 활성화는 «장비 상태», 정지는 작업 화면에서')]),
    ];
  }

  var fromHash = false;
  function hashPick() {                   // #/Debug?detail=res|scan|run[&res=<결과 이름>] — 처음 그릴 때 한 번
    if (fromHash) return;
    fromHash = true;
    var h = location.hash || '', i = h.indexOf('?');
    if (i < 0) return;
    var q = new URLSearchParams(h.slice(i + 1)), d = q.get('detail'), r = q.get('res'), f = q.get('pcd');
    if (d === 'res' || d === 'scan' || d === 'run' || d === 'fr5') S.tab = d;
    if (r) { S.res = r; S.autoRes = false; }
    if (f) { if (S.tab === 'res') S.tab = 'scan'; later(function () { showPcd(f); }); }   // &pcd=<스캔 경로> 바로 열기
  }

  window.LiveDetail = function (h, ctx) {
    C = ctx; C.h = h;
    hashPick();
    if (S.results === null && !S.listBusy) later(loadLists);
    if (S.tab === 'run' && S.runs === null && !S.runBusy) later(loadRuns);
    var X = ctx.X;
    // ctx.only: 지금 개발자 모드 탭에 맞는 것만 (live.js debugExtra — 카메라 = 촬영 PCD, 정합·검증 = 정합 결과 3D, 본딩 = FR5 · 토출 기록, 로그 = 토출 기록)
    var ALL = [{ id: 'res', t: '정합 결과 3D' }, { id: 'scan', t: '촬영 PCD' }, { id: 'run', t: '토출 기록' }, { id: 'fr5', t: 'FR5 관절 3D' }];
    var tabs = ctx.only ? ALL.filter(function (t) { return ctx.only.indexOf(t.id) >= 0; }) : ALL;
    if (!tabs.length) return null;
    var pick = function (id) {
      var prev = S.tab;
      S.tab = id;
      if (prev === 'fr5' && id !== 'fr5') { frStop(); if (S.view && S.view.kind === 'fr5') { closeView(); if (id === 'res') return; } }
      if (id === 'run') loadRuns();
      if (id === 'scan') loadLists();
      if (id === 'fr5') { if (S.view && S.view.kind !== 'fr5') S.view = null; frShow(); return; }
      if (id !== 'res' && S.view && S.view.kind === 'res') { closeView(); return; }
      rr();
    };
    var ok = tabs.some(function (t) { return t.id === S.tab; });
    if (!ok) {                                       // 개발자 모드 탭이 바뀌어 지금 보던 것이 여기 안 맞으면 맞는 첫 번째로 (그리는 중에는 안 바꿈)
      var nt = tabs[0].id;
      later(function () { if (C && C.only && C.only.indexOf(S.tab) < 0) pick(nt); });
    }
    var body = !ok ? [h('div', { style: 'font-size:14px;color:' + COL.sub + ';' }, '불러오는 중…')]
      : S.tab === 'scan' ? scanTab(h) : S.tab === 'run' ? runTab(h) : S.tab === 'fr5' ? frTab(h) : resTab(h);
    var one = tabs.length === 1;
    return h('section', { style: X.card, 'aria-label': '상세 화면' }, [
      h('div', { style: 'display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:8px;margin-bottom:6px;' }, [
        h('h2', { style: X.h }, one ? tabs[0].t : '상세 화면'),
        h('span', { style: X.sub }, tabs.map(function (t) { return t.t; }).join(' · ') + ' · 읽기만')]),
      one ? null : h('div', { style: X.sec }, [
        h('div', { style: 'display:flex;flex-wrap:wrap;align-items:center;gap:10px;' }, [ctx.xseg(h, tabs, S.tab, pick, false)]),
      ]),
      h('div', { style: X.sec }, body),
    ]);
  };
  // live.js «현재 상태 촬영» 카드(개발자 모드 «카메라» 탭)의 [3D 보기] · 새 촬영 자동 열기 — «촬영 PCD» 탭에 그 PCD 를 연다 (스캔 폴더 check/ 안)
  window.LiveDetail.showPcd = function (path, title) {
    if (!C || !path) return;
    S.tab = 'scan';
    showPcd(path, title);
  };
})();

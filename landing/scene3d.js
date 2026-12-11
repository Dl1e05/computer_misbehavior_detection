// The 3D version of the landing's scroll scene (Three.js from a CDN).
//
// The page's scroll script drives it with
//   window.CrimetorScene3D.setState({ progress: 0..1, scenario: 'vandalism' | 'fire', compact: bool })
// on the same timeline as the SVG scene. The story: a night view of the
// campus, the camera flies in through the window of room 204, then the
// incident (vandalism or fire), its detection and the alert. The SVG stays
// underneath and is
// what visitors see whenever 3D cannot run: reduced motion, no WebGL, the
// library not loading (offline), or a lost GPU context.
(function () {
  const host = document.querySelector('[data-crimetor-scene3d]');
  const stage = host && host.closest('.visual-stage');
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  if (!host || reducedMotion.matches) return;

  const THREE_URL = 'https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js';
  const clamp = (value, min = 0, max = 1) => Math.max(min, Math.min(max, value));
  const smooth = (start, end, value) => {
    const t = clamp((value - start) / (end - start));
    return t * t * (3 - 2 * t);
  };

  let state = { progress: 0, scenario: 'vandalism', compact: false };

  // Scroll progress at which each beat happens. The page's chapter cards
  // switch at 0.35, 0.59 and 0.79, and the phone comes in from 0.72.
  const TL = {
    flight: [0.02, 0.36], coneIn: [0.3, 0.42], lock: [0.42, 0.5],
    glance: [0.36, 0.385, 0.4, 0.425], lift: [0.4, 0.44], lower: [0.66, 0.74],
    stroke1: [0.44, 0.56], stroke2: [0.575, 0.66], back: [0.68, 0.78], caught: [0.71, 0.82],
    warmth: [0.36, 0.53], flames: [0.37, 0.6], smoke: [[0.45, 0.64], [0.53, 0.72], [0.6, 0.81]],
    push: [0.5, 0.66], detect: [0.58, 0.72], alarm: 0.67
  };
  const at = (range, p) => smooth(range[0], range[1], p);
  let renderer = null, scene = null, canvas = null, renderFrame = null, resize = null;
  let resizeObserver = null, screenObserver = null;
  let stopped = false, running = false, onScreen = true, frameId = 0, lastNow = 0, clock = 0;

  function fallback() {
    if (stopped) return;
    stopped = true;
    stopLoop();
    stage?.classList.remove('is-3d');
    document.documentElement.classList.remove('scene-3d-ready');
    host.dataset.ready = 'false';
    resizeObserver?.disconnect();
    screenObserver?.disconnect();
    document.removeEventListener('visibilitychange', updateLoop);
    window.removeEventListener('resize', onResize);
    reducedMotion.removeEventListener('change', onMotionPreference);
    canvas?.removeEventListener('webglcontextlost', onContextLost);
    canvas?.remove();
    const resources = new Set();
    scene?.traverse((object) => {
      if (object.geometry) resources.add(object.geometry);
      const materials = Array.isArray(object.material) ? object.material : [object.material];
      for (const material of materials) {
        if (!material) continue;
        resources.add(material);
        if (material.map) resources.add(material.map);
      }
    });
    resources.forEach((resource) => resource.dispose());
    renderer?.dispose();
    renderer = scene = canvas = renderFrame = resize = null;
  }

  function onContextLost(event) {
    event.preventDefault();
    fallback();
  }

  function onMotionPreference(event) {
    if (event.matches) fallback();
  }

  function onResize() {
    if (!stopped && resize) resize();
  }

  function frame(now) {
    if (!running) return;
    clock += Math.min(0.05, Math.max(0, (now - lastNow) / 1000));
    lastNow = now;
    try {
      renderFrame();
    } catch {
      fallback();
      return;
    }
    frameId = window.requestAnimationFrame(frame);
  }

  function stopLoop() {
    running = false;
    if (frameId) window.cancelAnimationFrame(frameId);
    frameId = 0;
  }

  // Animate only while the scene is on screen and the tab is visible.
  function updateLoop() {
    const wanted = !stopped && renderFrame && onScreen && document.visibilityState === 'visible';
    if (wanted && !running) {
      running = true;
      lastNow = performance.now();
      frameId = window.requestAnimationFrame(frame);
    } else if (!wanted && running) {
      stopLoop();
    }
  }

  function setState(next) {
    if (!next || typeof next !== 'object') return;
    const progress = Number(next.progress);
    state = {
      progress: Number.isFinite(progress) ? clamp(progress) : 0,
      scenario: next.scenario === 'fire' ? 'fire' : 'vandalism',
      compact: Boolean(next.compact)
    };
  }

  reducedMotion.addEventListener('change', onMotionPreference);
  window.CrimetorScene3D = { setState };
  import(THREE_URL).then(build).catch(fallback);

  function build(T) {
    if (stopped) return;
    const V = (x = 0, y = 0, z = 0) => new T.Vector3(x, y, z);
    const UP = V(0, 1, 0), DOWN = V(0, -1, 0);

    renderer = new T.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    canvas = renderer.domElement;
    canvas.className = 'scene-3d-canvas';
    canvas.setAttribute('aria-hidden', 'true');
    canvas.addEventListener('webglcontextlost', onContextLost);
    host.appendChild(canvas);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = T.PCFSoftShadowMap;
    renderer.toneMapping = T.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.2;

    scene = new T.Scene();
    scene.background = new T.Color(0x0b1118);
    scene.fog = new T.Fog(0x0b1118, 11, 24);
    const camera = new T.PerspectiveCamera(40, 16 / 9, 0.05, 700);

    // ---------- helpers ----------
    function seeded(seed) {
      return () => {
        seed = (seed + 0x6d2b79f5) | 0;
        let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    }
    const rand = seeded(204);
    const std = (color, roughness = 0.85, extra = {}) => new T.MeshStandardMaterial({ color, roughness, ...extra });

    function texture(width, height, draw, repeat) {
      const surface = document.createElement('canvas');
      surface.width = width;
      surface.height = height;
      draw(surface.getContext('2d'), width, height);
      const map = new T.CanvasTexture(surface);
      map.colorSpace = T.SRGBColorSpace;
      map.anisotropy = 4;
      if (repeat) {
        map.wrapS = map.wrapT = T.RepeatWrapping;
        map.repeat.set(repeat[0], repeat[1]);
      }
      return map;
    }

    function radial(stops) {
      return texture(128, 128, (g, w, h) => {
        const gradient = g.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w / 2);
        stops.forEach(([at, color]) => gradient.addColorStop(at, color));
        g.fillStyle = gradient;
        g.fillRect(0, 0, w, h);
      });
    }

    function roundedBox(size, radius) {
      radius = Math.max(0, Math.min(radius, ...size.map((value) => value * 0.49)));
      const geometry = new T.BoxGeometry(1, 1, 1, 8, 8, 8);
      const position = geometry.attributes.position;
      const normal = geometry.attributes.normal;
      const inner = V(...size).multiplyScalar(0.5).addScalar(-radius);
      const vertex = V(), inset = V(), bevel = V();
      // The inner half of each face stays flat; the outer quarter bends into the bevel.
      for (let i = 0; i < position.count; i++) {
        vertex.fromBufferAttribute(position, i);
        for (const axis of ['x', 'y', 'z']) {
          const direction = Math.sign(vertex[axis]);
          const distance = Math.abs(vertex[axis]) * 4;
          inset[axis] = direction * Math.min(1, distance) * inner[axis];
          bevel[axis] = direction * Math.max(0, distance - 1);
        }
        bevel.normalize();
        vertex.copy(inset).addScaledVector(bevel, radius);
        position.setXYZ(i, vertex.x, vertex.y, vertex.z);
        normal.setXYZ(i, bevel.x, bevel.y, bevel.z);
      }
      return geometry;
    }

    function mesh(parent, geometry, material, position = [0, 0, 0], options = {}) {
      const item = new T.Mesh(geometry, material);
      item.position.set(...position);
      if (options.rotation) item.rotation.set(...options.rotation);
      if (options.scale) item.scale.set(...options.scale);
      item.castShadow = options.cast !== false;
      item.receiveShadow = options.receive !== false;
      parent.add(item);
      return item;
    }
    const box = (parent, size, position, material, radius = 0, options) =>
      mesh(parent, radius ? roundedBox(size, radius) : new T.BoxGeometry(...size), material, position, options);
    const group = (parent, position = [0, 0, 0]) => {
      const item = new T.Group();
      item.position.set(...position);
      parent.add(item);
      return item;
    };

    // ---------- room ----------
    const W = 9.2, H = 3.3, BACK = -4, FRONT = 6, DEPTH = FRONT - BACK;
    const room = group(scene);

    const floorMap = texture(512, 512, (g, w, h) => {
      g.fillStyle = '#1d1a17';
      g.fillRect(0, 0, w, h);
      const rows = 8, rowHeight = h / rows;
      for (let row = 0; row < rows; row++) {
        let x = -rand() * 220;
        while (x < w) {
          const length = 150 + rand() * 170, shade = 46 + rand() * 18;
          g.fillStyle = `rgb(${shade + 10},${shade + 3},${shade - 6})`;
          g.fillRect(x + 1.5, row * rowHeight + 1.5, length - 3, rowHeight - 3);
          g.strokeStyle = 'rgba(0,0,0,0.13)';
          for (let i = 0; i < 4; i++) {
            const y = row * rowHeight + 5 + rand() * (rowHeight - 10);
            g.beginPath();
            g.moveTo(x + 5, y);
            g.lineTo(x + length - 5, y + (rand() - 0.5) * 4);
            g.stroke();
          }
          x += length;
        }
      }
    }, [3, 3.3]);
    mesh(room, new T.PlaneGeometry(W, DEPTH), std(0xffffff, 0.78, { map: floorMap }),
      [0, 0, BACK + DEPTH / 2], { rotation: [-Math.PI / 2, 0, 0], cast: false });
    // Ceiling and walls are solid boxes that cast shadows: the moonlight may
    // only come in through the window.
    box(room, [W + 0.4, 0.2, DEPTH], [0, H + 0.1, BACK + DEPTH / 2], std(0x151c24, 1));

    const wallMat = std(0x26323d, 0.95), lowerWallMat = std(0x1b252e, 0.9), trimMat = std(0x34424e, 0.6);
    for (const side of [-1, 1]) {
      box(room, [0.2, H, DEPTH], [side * (W / 2 + 0.1), H / 2, BACK + DEPTH / 2], wallMat);
      box(room, [0.03, 1.0, DEPTH], [side * (W / 2 - 0.015), 0.5, BACK + DEPTH / 2], lowerWallMat, 0, { cast: false });
      box(room, [0.05, 0.05, DEPTH], [side * (W / 2 - 0.025), 1.0, BACK + DEPTH / 2], trimMat, 0, { cast: false });
    }

    // Back wall built around the window opening, so moonlight only comes in
    // through the window and throws its shape onto the floor.
    const win = { x: -3.05, y: 1.75, w: 1.5, h: 1.6 };
    const wallT = 0.2, wallZ = BACK - wallT / 2;
    const winLeft = win.x - win.w / 2, winRight = win.x + win.w / 2;
    box(room, [winLeft + W / 2, H, wallT], [(winLeft - W / 2) / 2, H / 2, wallZ], wallMat);
    box(room, [W / 2 - winRight, H, wallT], [(winRight + W / 2) / 2, H / 2, wallZ], wallMat);
    box(room, [win.w, win.y - win.h / 2, wallT], [win.x, (win.y - win.h / 2) / 2, wallZ], wallMat);
    box(room, [win.w, H - win.y - win.h / 2, wallT], [win.x, (H + win.y + win.h / 2) / 2, wallZ], wallMat);
    box(room, [W, 1.0, 0.03], [0, 0.5, BACK + 0.015], lowerWallMat, 0, { cast: false });
    box(room, [W, 0.05, 0.05], [0, 1.0, BACK + 0.025], trimMat, 0, { cast: false });
    box(room, [W, 0.12, 0.04], [0, 0.06, BACK + 0.02], trimMat, 0, { cast: false });

    // Front wall, with the window of room 204 the camera flies in through.
    const ENTRY = { x0: -1.01, x1: 0.31, y0: 1.3, y1: 2.65 };
    const frontZ = FRONT + 0.05;
    box(room, [ENTRY.x0 + W / 2, H, 0.1], [(ENTRY.x0 - W / 2) / 2, H / 2, frontZ], wallMat);
    box(room, [W / 2 - ENTRY.x1, H, 0.1], [(ENTRY.x1 + W / 2) / 2, H / 2, frontZ], wallMat);
    box(room, [ENTRY.x1 - ENTRY.x0, ENTRY.y0, 0.1], [(ENTRY.x0 + ENTRY.x1) / 2, ENTRY.y0 / 2, frontZ], wallMat);
    box(room, [ENTRY.x1 - ENTRY.x0, H - ENTRY.y1, 0.1], [(ENTRY.x0 + ENTRY.x1) / 2, (H + ENTRY.y1) / 2, frontZ], wallMat);

    const skyMap = texture(64, 256, (g, w, h) => {
      const gradient = g.createLinearGradient(0, 0, 0, h);
      gradient.addColorStop(0, '#0f2230');
      gradient.addColorStop(0.7, '#1f4352');
      gradient.addColorStop(1, '#2d5a62');
      g.fillStyle = gradient;
      g.fillRect(0, 0, w, h);
    });
    mesh(room, new T.PlaneGeometry(win.w, win.h), new T.MeshBasicMaterial({ map: skyMap, fog: false }),
      [win.x, win.y, BACK - 0.12], { cast: false, receive: false });
    const frameMat = std(0x3b4955, 0.5);
    for (const [size, position] of [
      [[win.w + 0.1, 0.07, 0.12], [win.x, win.y + win.h / 2, BACK - 0.02]],
      [[win.w + 0.1, 0.09, 0.2], [win.x, win.y - win.h / 2, BACK]],
      [[0.07, win.h, 0.12], [winLeft, win.y, BACK - 0.02]],
      [[0.07, win.h, 0.12], [winRight, win.y, BACK - 0.02]],
      [[0.04, win.h, 0.06], [win.x, win.y, BACK - 0.05]],
      [[win.w, 0.04, 0.06], [win.x, win.y + 0.12, BACK - 0.05]]
    ]) box(room, size, position, frameMat);

    // Blackboard with faint chalk notes.
    const board = { x: 0.35, y: 1.6, w: 3.4, h: 1.2, z: BACK + 0.056 };
    const boardMap = texture(1024, 362, (g, w, h) => {
      const gradient = g.createLinearGradient(0, 0, 0, h);
      gradient.addColorStop(0, '#20403a');
      gradient.addColorStop(1, '#183530');
      g.fillStyle = gradient;
      g.fillRect(0, 0, w, h);
      for (let i = 0; i < 80; i++) {
        g.fillStyle = `rgba(215,232,222,${0.012 + rand() * 0.03})`;
        g.beginPath();
        g.ellipse(rand() * w, rand() * h, 30 + rand() * 110, 10 + rand() * 30, rand() * Math.PI, 0, Math.PI * 2);
        g.fill();
      }
      g.fillStyle = 'rgba(232,240,234,0.36)';
      g.font = '30px "Segoe Print", "Comic Sans MS", cursive';
      g.fillText('Лекция 12. Интегралы', 60, 62);
      g.font = '26px "Segoe Print", "Comic Sans MS", cursive';
      g.fillText('∫ f(x) dx = F(b) − F(a)', 72, 112);
      g.strokeStyle = 'rgba(232,240,234,0.22)';
      g.lineWidth = 3;
      g.beginPath();
      g.moveTo(60, 330);
      g.lineTo(960, 326);
      g.stroke();
    });
    const aluminium = std(0x56636d, 0.35, { metalness: 0.6 });
    box(room, [board.w + 0.12, board.h + 0.12, 0.05], [board.x, board.y, BACK + 0.025], aluminium, 0.015);
    mesh(room, new T.PlaneGeometry(board.w, board.h), std(0xffffff, 0.92, { map: boardMap }),
      [board.x, board.y, board.z], { cast: false });
    box(room, [board.w + 0.1, 0.035, 0.09], [board.x, board.y - board.h / 2 - 0.06, BACK + 0.07], aluminium, 0.01);
    box(room, [0.07, 0.02, 0.02], [board.x + 1.1, board.y - board.h / 2 - 0.035, BACK + 0.07], std(0xe8e6dd, 0.9), 0.008);

    // Desks and chairs.
    const woodMat = std(0x5a4231, 0.7), legMat = std(0x2a333b, 0.45, { metalness: 0.4 }), seatMat = std(0x3e4c58, 0.75);
    // The front row leaves an aisle in the middle, so desks never hide the board.
    for (const [z, row] of [[-1.35, [-2.7, 2.7]], [0.55, [-2.7, 0, 2.7]]]) {
      for (const x of row) {
        const desk = group(room, [x, 0, z]);
        box(desk, [1.3, 0.045, 0.62], [0, 0.75, 0], woodMat, 0.012);
        box(desk, [1.22, 0.24, 0.02], [0, 0.6, -0.28], legMat);
        for (const dx of [-0.6, 0.6]) for (const dz of [-0.26, 0.26]) box(desk, [0.04, 0.73, 0.04], [dx, 0.365, dz], legMat);
        for (const dx of [-0.32, 0.32]) {
          const chair = group(desk, [dx, 0, 0.62]);
          box(chair, [0.42, 0.04, 0.4], [0, 0.46, 0], seatMat, 0.012);
          box(chair, [0.42, 0.28, 0.03], [0, 0.74, 0.19], seatMat, 0.012);
          for (const cx of [-0.18, 0.18]) for (const cz of [-0.17, 0.17]) box(chair, [0.025, 0.45, 0.025], [cx, 0.225, cz], legMat);
          for (const cx of [-0.18, 0.18]) box(chair, [0.025, 0.3, 0.025], [cx, 0.6, 0.19], legMat);
        }
      }
    }

    // Ceiling lamps (switched off: it is night).
    for (const x of [-1.8, 1.8]) for (const z of [-2.2, 1.0]) {
      box(room, [1.4, 0.07, 0.26], [x, H - 0.05, z], std(0x2b333b, 0.5), 0.02, { cast: false });
      box(room, [1.3, 0.01, 0.18], [x, H - 0.09, z], std(0x3a444c, 0.3, { emissive: 0x16202a }), 0, { cast: false });
    }

    // ---------- light ----------
    const hemi = new T.HemisphereLight(0x7690a0, 0x1a1512, 1.7);
    scene.add(hemi);
    const moon = new T.DirectionalLight(0xa6cce0, 2.6);
    moon.position.set(-6.5, 6.5, -10);
    moon.target.position.set(-1.8, 0, 0.8);
    moon.castShadow = true;
    moon.shadow.mapSize.set(2048, 2048);
    Object.assign(moon.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 1, far: 32 });
    moon.shadow.bias = -0.0004;
    moon.shadow.normalBias = 0.02;
    scene.add(moon, moon.target);
    const key = new T.SpotLight(0xffe2c4, 42, 0, 0.8, 0.9, 2);
    key.position.set(0.6, H - 0.1, 0.4);
    key.target.position.set(0.6, 0.9, BACK);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.bias = -0.0005;
    key.shadow.normalBias = 0.02;
    scene.add(key, key.target);
    const front = new T.DirectionalLight(0x7d97aa, 0.85);
    front.position.set(1, 4, 9);
    scene.add(front);

    // ---------- CCTV camera ----------
    const cctv = group(room, [-4.25, 2.82, -3.15]);
    cctv.lookAt(1.0, 1.15, -3.45);
    const housing = std(0xe6e4dc, 0.42), dark = std(0x1d2830, 0.4), metal = std(0x52606a, 0.35, { metalness: 0.6 });
    box(cctv, [0.22, 0.17, 0.42], [0, 0, 0], housing, 0.05);
    box(cctv, [0.26, 0.02, 0.5], [0, 0.094, 0.04], housing, 0.009);
    for (const x of [-0.125, 0.125]) box(cctv, [0.012, 0.05, 0.38], [x, 0.07, 0.08], housing, 0.005);
    box(cctv, [0.19, 0.14, 0.03], [0, 0, 0.215], dark, 0.02);
    const lens = mesh(cctv, new T.CylinderGeometry(0.052, 0.058, 0.06, 32), metal, [0, -0.005, 0.24], { rotation: [Math.PI / 2, 0, 0] });
    lens.castShadow = false;
    mesh(cctv, new T.SphereGeometry(0.046, 24, 12), std(0x15303d, 0.1, { metalness: 0.3 }), [0, -0.005, 0.262],
      { scale: [1, 1, 0.35], cast: false });
    mesh(cctv, new T.SphereGeometry(0.012, 12, 8), new T.MeshBasicMaterial({ color: 0xd8f0f4 }), [-0.015, 0.01, 0.276],
      { scale: [1.3, 0.8, 0.3], cast: false });
    const led = new T.MeshBasicMaterial({ color: 0x7fdc8a, toneMapped: false });
    mesh(cctv, new T.SphereGeometry(0.011, 12, 8), led, [0.07, -0.05, 0.226], { cast: false });
    for (const z of [-0.12, -0.07, -0.02]) box(cctv, [0.005, 0.05, 0.018], [0.111, -0.02, z], dark, 0, { cast: false });
    // A soft cool light on the camera, for the opening close-up.
    const cctvFill = new T.PointLight(0xc7dceb, 1.6, 3.2, 2);
    cctvFill.position.copy(cctv.localToWorld(V(0.5, 0.25, 0.6)));
    room.add(cctvFill);
    const mountPoint = V(-W / 2 + 0.02, 2.9, -3.15);
    const joint = V(), armDir = V();
    box(room, [0.03, 0.2, 0.16], mountPoint.toArray(), metal, 0.01);
    const arm = mesh(room, new T.CylinderGeometry(0.022, 0.022, 1, 16), metal);
    function placeArm() {
      cctv.updateMatrixWorld(true);
      cctv.localToWorld(joint.set(0, -0.02, -0.21));
      arm.position.copy(mountPoint).lerp(joint, 0.5);
      arm.scale.y = mountPoint.distanceTo(joint);
      arm.quaternion.setFromUnitVectors(UP, armDir.copy(joint).sub(mountPoint).normalize());
    }
    // The camera sweeps the room until something happens, then locks on.
    const sweep = V(), cctvAim = V();
    function aimCctv(p, incident) {
      sweep.set(0.9 + 2.3 * Math.sin(clock * 0.42), 1.25 + 0.2 * Math.sin(clock * 0.31), -3.5);
      cctvAim.copy(sweep).lerp(incident, at(TL.lock, p));
      cctv.lookAt(cctvAim);
      placeArm();
    }

    // What the camera sees: a dashed pyramid, like the SVG's field of view.
    const reach = 6.4, spreadX = Math.tan(0.45) * reach, spreadY = Math.tan(0.27) * reach;
    const apex = [0, -0.005, 0.27];
    const corners = [[-spreadX, -spreadY], [spreadX, -spreadY], [spreadX, spreadY], [-spreadX, spreadY]]
      .map(([x, y]) => [x, y - 0.005, reach]);
    const conePositions = [];
    for (let i = 0; i < 4; i++) conePositions.push(...apex, ...corners[i], ...corners[(i + 1) % 4]);
    const coneGeometry = new T.BufferGeometry();
    coneGeometry.setAttribute('position', new T.Float32BufferAttribute(conePositions, 3));
    const coneMat = new T.MeshBasicMaterial({ color: 0x7fd1c0, transparent: true, opacity: 0, depthWrite: false,
      side: T.DoubleSide, blending: T.AdditiveBlending, toneMapped: false });
    const cone = mesh(cctv, coneGeometry, coneMat, [0, 0, 0], { cast: false, receive: false });
    const edgePositions = [];
    for (const corner of corners) edgePositions.push(...apex, ...corner);
    const edgeGeometry = new T.BufferGeometry();
    edgeGeometry.setAttribute('position', new T.Float32BufferAttribute(edgePositions, 3));
    const edgeMat = new T.LineDashedMaterial({ color: 0x9be3d2, dashSize: 0.14, gapSize: 0.1, transparent: true, opacity: 0, depthWrite: false });
    const edges = new T.LineSegments(edgeGeometry, edgeMat);
    edges.computeLineDistances();
    cctv.add(edges);

    // ---------- detection frames ----------
    function label(text) {
      const map = texture(512, 112, (g, w, h) => {
        g.fillStyle = 'rgba(16,20,26,0.82)';
        g.fillRect(6, 6, w - 12, h - 12);
        g.strokeStyle = '#e8433a';
        g.lineWidth = 6;
        g.strokeRect(6, 6, w - 12, h - 12);
        g.fillStyle = '#f1efe8';
        g.font = '600 50px "Segoe UI", Arial, sans-serif';
        g.textAlign = 'center';
        g.textBaseline = 'middle';
        g.fillText(text, w / 2, h / 2 + 2);
      });
      return new T.MeshBasicMaterial({ map, transparent: true, opacity: 0, depthWrite: false, toneMapped: false });
    }
    const bracketMat = new T.MeshBasicMaterial({ color: 0xff4d44, transparent: true, opacity: 0, depthWrite: false, toneMapped: false });
    const scanMat = new T.MeshBasicMaterial({ color: 0xff5a4f, transparent: true, opacity: 0, depthWrite: false,
      blending: T.AdditiveBlending, toneMapped: false });
    function detectionFrame(parent, width, height, position, labelMat) {
      const frame = group(parent, position);
      const arm = Math.min(width, height) * 0.16, thickness = 0.03;
      for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
        mesh(frame, new T.PlaneGeometry(arm, thickness), bracketMat,
          [sx * (width / 2 - arm / 2), sy * height / 2, 0], { cast: false, receive: false });
        mesh(frame, new T.PlaneGeometry(thickness, arm), bracketMat,
          [sx * width / 2, sy * (height / 2 - arm / 2), 0], { cast: false, receive: false });
      }
      const tag = mesh(frame, new T.PlaneGeometry(0.82, 0.18), labelMat,
        [-width / 2 + 0.43, height / 2 + 0.15, 0], { cast: false, receive: false });
      tag.renderOrder = 2;
      // A scan line runs over the area while the system "looks" at it.
      const scan = mesh(frame, new T.PlaneGeometry(width * 0.96, 0.025), scanMat, [0, 0, 0.002], { cast: false, receive: false });
      frame.userData = { labelMat, scan, height };
      frame.visible = false;
      return frame;
    }

    // ---------- the mannequin ----------
    const DOLL = { upper: 0.29, fore: 0.26, thigh: 0.43, shin: 0.43, hip: 0.93 };
    const ball = new T.SphereGeometry(1, 28, 18);
    function createMannequin(bodyMat, jointMat) {
      const root = new T.Group();
      const part = (parent, geometry, material, position, scale) => mesh(parent, geometry, material, position, { scale });
      const capsule = (radius, length) => new T.CapsuleGeometry(radius, Math.max(0.001, length - radius * 2), 8, 20);
      const joint = (parent, radius) => part(parent, ball, jointMat, [0, 0, 0], [radius, radius, radius]);

      const pelvis = group(root, [0, DOLL.hip + 0.06, 0]);
      part(pelvis, ball, bodyMat, [0, 0, 0], [0.155, 0.115, 0.105]);
      const spine = group(pelvis, [0, 0.08, 0]);
      part(spine, ball, jointMat, [0, 0.02, 0], [0.085, 0.06, 0.075]);
      part(spine, ball, bodyMat, [0, 0.11, 0], [0.125, 0.105, 0.09]);
      const chest = group(spine, [0, 0.19, 0]);
      part(chest, ball, bodyMat, [0, 0.15, -0.005], [0.175, 0.19, 0.11]);
      part(chest, ball, bodyMat, [0, 0.26, -0.005], [0.2, 0.075, 0.1]);
      const neck = group(chest, [0, 0.33, 0]);
      part(neck, capsule(0.038, 0.12), bodyMat, [0, 0.04, 0]);
      const head = group(neck, [0, 0.09, 0]);
      part(head, ball, bodyMat, [0, 0.115, 0.01], [0.09, 0.12, 0.102]);
      part(head, ball, bodyMat, [0, 0.055, 0.045], [0.062, 0.055, 0.062]);

      const arms = [1, -1].map((side) => {
        const shoulder = group(chest, [side * 0.205, 0.255, -0.005]);
        joint(shoulder, 0.05);
        const upper = group(shoulder);
        part(upper, capsule(0.043, DOLL.upper), bodyMat, [0, -DOLL.upper / 2, 0]);
        const elbow = group(upper, [0, -DOLL.upper, 0]);
        joint(elbow, 0.038);
        const fore = group(elbow);
        part(fore, capsule(0.034, DOLL.fore), bodyMat, [0, -DOLL.fore / 2, 0]);
        const wrist = group(fore, [0, -DOLL.fore, 0]);
        joint(wrist, 0.026);
        const hand = group(wrist);
        part(hand, ball, bodyMat, [0, -0.06, 0.004], [0.036, 0.066, 0.02]);
        part(hand, ball, bodyMat, [side * -0.028, -0.032, 0.018], [0.014, 0.032, 0.014]);
        return { side, shoulder, upper, fore, wrist, hand };
      });

      const legs = [1, -1].map((side) => {
        const hip = group(pelvis, [side * 0.088, -0.06, 0]);
        joint(hip, 0.066);
        const thigh = group(hip);
        part(thigh, capsule(0.064, DOLL.thigh), bodyMat, [0, -DOLL.thigh / 2, 0]);
        const knee = group(thigh, [0, -DOLL.thigh, 0]);
        joint(knee, 0.05);
        const shin = group(knee);
        part(shin, capsule(0.047, DOLL.shin), bodyMat, [0, -DOLL.shin / 2, 0]);
        const ankle = group(shin, [0, -DOLL.shin, 0]);
        joint(ankle, 0.033);
        const foot = group(ankle);
        mesh(foot, roundedBox([0.085, 0.055, 0.23], 0.027), bodyMat, [0, -0.03, 0.055]);
        return { side, thigh, shin, foot };
      });

      return { root, pelvis, spine, chest, neck, head, arms, legs };
    }

    // Two-bone IK: put the wrist on `target`, the elbow bending towards `pole`.
    const ikS = V(), ikE = V(), ikT = V(), ikU = V(), ikV = V(), ikDir = V();
    const ikQ = new T.Quaternion(), ikParent = new T.Quaternion();
    function aim(bone, from, to) {
      ikDir.subVectors(to, from).normalize();
      ikQ.setFromUnitVectors(DOWN, ikDir);
      bone.parent.getWorldQuaternion(ikParent).invert();
      bone.quaternion.copy(ikParent.multiply(ikQ));
      bone.updateMatrixWorld(true);
    }
    function reachFor(arm, target, pole) {
      arm.upper.getWorldPosition(ikS);
      const a = DOLL.upper, b = DOLL.fore;
      const distance = clamp(ikS.distanceTo(target), 0.08, (a + b) * 0.995);
      ikU.subVectors(target, ikS).normalize();
      ikT.copy(ikS).addScaledVector(ikU, distance);
      const cos = clamp((a * a + distance * distance - b * b) / (2 * a * distance), -1, 1);
      const sin = Math.sqrt(1 - cos * cos);
      ikV.copy(pole).addScaledVector(ikU, -pole.dot(ikU)).normalize();
      ikE.copy(ikS).addScaledVector(ikU, a * cos).addScaledVector(ikV, a * sin);
      aim(arm.upper, ikS, ikE);
      aim(arm.fore, ikE, ikT);
    }

    function relax(doll, breath) {
      doll.root.updateMatrixWorld(true);
      doll.pelvis.rotation.set(0, 0, 0);
      doll.spine.rotation.set(0.015 * breath, 0, 0);
      doll.chest.rotation.set(0.02 * breath, 0, 0);
      doll.neck.rotation.set(0, 0, 0);
      doll.head.rotation.set(0, 0, 0);
      for (const arm of doll.arms) {
        arm.upper.rotation.set(0.04, 0, arm.side * (0.1 + 0.01 * breath));
        arm.fore.rotation.set(-0.2, 0, 0);
        arm.hand.rotation.set(0, 0, 0);
      }
      for (const leg of doll.legs) {
        leg.thigh.rotation.set(0, 0, leg.side * 0.03);
        leg.shin.rotation.set(0, 0, 0);
        leg.foot.rotation.set(0, 0, -leg.side * 0.03);
      }
    }

    const look = V(), lookLocal = V();
    function lookAt(doll, target, amount, limit = 1.15) {
      doll.root.updateMatrixWorld(true);
      doll.chest.worldToLocal(lookLocal.copy(target)).sub(doll.neck.position);
      const yaw = clamp(Math.atan2(lookLocal.x, lookLocal.z), -limit, limit);
      const pitch = clamp(-Math.atan2(lookLocal.y - 0.1, Math.hypot(lookLocal.x, lookLocal.z)), -0.5, 0.45);
      doll.neck.rotation.y = yaw * 0.35 * amount;
      doll.head.rotation.set(pitch * amount, yaw * 0.65 * amount, 0);
    }

    // ---------- vandalism ----------
    const vandalGroup = group(room);
    const dollMat = std(0xd9d2c6, 0.5);
    const dollJoint = std(0x8c857b, 0.38, { metalness: 0.15 });
    const vandal = createMannequin(dollMat, dollJoint);
    vandalGroup.add(vandal.root);
    const VANDAL_YAW = Math.PI - 0.42;
    vandal.root.rotation.y = VANDAL_YAW;

    const can = group(vandalGroup);
    const canRed = std(0xd23b30, 0.32, { metalness: 0.25 });
    mesh(can, new T.CylinderGeometry(0.032, 0.032, 0.16, 24), canRed, [0, 0, 0]);
    mesh(can, new T.CylinderGeometry(0.033, 0.033, 0.035, 24), std(0xe9e4da, 0.5), [0, -0.035, 0]);
    mesh(can, new T.CylinderGeometry(0.024, 0.032, 0.025, 24), metal, [0, 0.092, 0]);
    box(can, [0.024, 0.02, 0.03], [0, 0.112, 0.008], dark, 0.006);
    const nozzle = V(0, 0.112, 0.026);

    const graffiti = group(room, [board.x, board.y, board.z + 0.004]);
    const strokeSegments = 90, strokeSides = 8;
    const paintMat = new T.MeshBasicMaterial({ color: 0xff4a3d, toneMapped: false });
    const paintGlow = new T.MeshBasicMaterial({ color: 0xff3b30, transparent: true, opacity: 0.16,
      blending: T.AdditiveBlending, depthWrite: false, toneMapped: false });
    function stroke(points, radius) {
      const curve = new T.CatmullRomCurve3(points.map(([x, y]) => V(x, y, 0)));
      const make = (r, material) => {
        const geometry = new T.TubeGeometry(curve, strokeSegments, r, strokeSides, false);
        geometry.scale(1, 1, 0.12);
        return mesh(graffiti, geometry, material, [0, 0, 0], { cast: false, receive: false });
      };
      const tip = mesh(graffiti, ball, paintMat, [0, 0, 0], { scale: [radius, radius, radius * 0.12], cast: false, receive: false });
      return { curve, body: make(radius, paintMat), glow: make(radius * 1.9, paintGlow), tip };
    }
    function reveal(item, amount) {
      const count = Math.floor(strokeSegments * amount) * strokeSides * 6;
      item.body.geometry.setDrawRange(0, count);
      item.glow.geometry.setDrawRange(0, count);
      item.tip.visible = amount > 0.002;
      item.curve.getPointAt(clamp(amount), item.tip.position);
    }
    // Board-local points: one zigzag left to right, then an underline back.
    const paint = stroke([[-0.88, -0.2], [-0.55, 0.26], [-0.24, -0.1], [0.1, 0.3], [0.38, -0.1], [0.7, 0.31], [0.99, -0.16]], 0.07);
    const accent = stroke([[0.8, -0.33], [0.46, -0.29], [0.06, -0.42], [-0.34, -0.31], [-0.72, -0.41]], 0.047);

    const mistMat = new T.SpriteMaterial({ map: radial([[0, 'rgba(255,190,170,1)'], [1, 'rgba(255,120,100,0)']]),
      color: 0xff8a75, transparent: true, opacity: 0.85, blending: T.AdditiveBlending, depthWrite: false, toneMapped: false });
    const mist = Array.from({ length: 18 }, () => {
      const sprite = new T.Sprite(mistMat);
      sprite.visible = false;
      room.add(sprite);
      return sprite;
    });

    const vandalFrame = detectionFrame(graffiti, 2.35, 1.12, [0.06, -0.05, 0.03], label('ВАНДАЛИЗМ / 204'));

    const mark = V(), wristTarget = V(), restWrist = V(), restAim = V(), pole = V(), right = V(), canAim = new T.Matrix4();
    const canWorld = V(), canQ = new T.Quaternion(), parentQ = new T.Quaternion();
    const handTurn = new T.Quaternion().setFromAxisAngle(V(1, 0, 0), -Math.PI / 2);
    const paintEnd = paint.curve.getPointAt(1), accentStart = accent.curve.getPointAt(0);
    const cctvEye = cctv.position.clone();

    function updateVandal(p, breath) {
      const first = at(TL.stroke1, p), second = at(TL.stroke2, p);
      reveal(paint, first);
      reveal(accent, second);
      if (p <= TL.stroke1[1]) paint.curve.getPointAt(first, mark);
      else if (p >= TL.stroke2[0]) accent.curve.getPointAt(second, mark);
      else mark.copy(paintEnd).lerp(accentStart, smooth(TL.stroke1[1], TL.stroke2[0], p));
      mark.add(graffiti.position);

      const lift = at(TL.lift, p) * (1 - at(TL.lower, p));
      const back = at(TL.back, p);
      const caught = at(TL.caught, p);
      // Before starting, a nervous look back at the camera.
      const glance = smooth(TL.glance[0], TL.glance[1], p) * (1 - smooth(TL.glance[2], TL.glance[3], p));
      const root = vandal.root;
      relax(vandal, breath);
      root.position.set(mark.x - 0.6 - 0.15 * back, 0, BACK + 0.62 + 0.4 * back);
      root.rotation.y = VANDAL_YAW + 0.5 * caught;

      // Side steps while following the stroke.
      const phase = (first * 6 + second * 5 + back * 1.5) * Math.PI;
      const inMotion = (value) => value > 0 && value < 1;
      const moving = inMotion(first) || inMotion(second) || inMotion(back) ? 1 : 0;
      root.position.y = 0.012 * Math.abs(Math.sin(phase)) * moving;
      for (const leg of vandal.legs) {
        const step = Math.max(0, Math.sin(phase) * leg.side) * moving;
        leg.thigh.rotation.x = -0.32 * step;
        leg.thigh.rotation.z = leg.side * (0.04 + 0.08 * step);
        leg.shin.rotation.x = 0.62 * step;
        leg.foot.rotation.x = -0.25 * step;
      }

      // Lean into the board; the free arm comes up a little for balance.
      vandal.spine.rotation.x += 0.1 * lift;
      vandal.chest.rotation.y = -0.18 * lift + 0.25 * caught;
      const freeArm = vandal.arms[0];
      freeArm.upper.rotation.set(0.1 * lift, 0, 0.12 + 0.3 * lift);
      freeArm.fore.rotation.set(-0.2 - 0.9 * lift, 0, 0);

      // The spraying (right) arm: IK from a resting hold to in front of the mark.
      root.updateMatrixWorld(true);
      const sprayArm = vandal.arms[1];
      right.set(-1, 0, 0).applyQuaternion(root.quaternion);
      root.localToWorld(restWrist.set(-0.22, 0.86, 0.14));
      wristTarget.copy(mark).add(V(0, -0.07, 0.36)).lerp(restWrist, 1 - lift);
      pole.copy(right).multiplyScalar(0.9).add(V(0, -1, 0.35)).normalize();
      reachFor(sprayArm, wristTarget, pole);

      // The can points at the board while spraying, upright otherwise.
      sprayArm.wrist.getWorldPosition(canWorld);
      // At rest the can points ahead of the mannequin, level.
      restAim.set(0, 0, 1).applyQuaternion(root.quaternion).add(canWorld);
      look.copy(mark).lerp(restAim, 1 - lift);
      canAim.lookAt(look, canWorld, UP);
      canQ.setFromRotationMatrix(canAim);
      sprayArm.hand.parent.getWorldQuaternion(parentQ).invert();
      sprayArm.hand.quaternion.copy(parentQ).multiply(canQ).multiply(handTurn);
      can.quaternion.copy(canQ);
      can.position.copy(canWorld).add(V(0, -0.035, 0.07).applyQuaternion(canQ));

      lookAt(vandal, look.copy(mark).lerp(cctvEye, Math.max(caught, glance)), Math.max(lift, caught, glance, 0.35));
      vandal.chest.rotation.y += 0.3 * glance;

      const spraying = (first > 0.002 && first < 0.998) || (second > 0.002 && second < 0.998);
      const tip = canWorld.copy(nozzle).applyQuaternion(canQ).add(can.position);
      mist.forEach((sprite, index) => {
        sprite.visible = spraying;
        if (!spraying) return;
        const t = (clock * 2.4 + index / mist.length) % 1;
        sprite.position.copy(tip).lerp(mark, t);
        sprite.position.x += Math.sin(index * 2.3 + clock * 5) * 0.05 * t;
        sprite.position.y += Math.cos(index * 1.7 + clock * 4) * 0.05 * t;
        const size = 0.025 + 0.07 * t;
        sprite.scale.set(size, size, size);
      });
      mistMat.opacity = 0.7;
    }

    // ---------- fire ----------
    const fireGroup = group(room);
    const cabinet = group(fireGroup, [3.3, 0, BACK + 0.33]);
    const cabinetWood = std(0x6e4c35, 0.68), cabinetDark = std(0x4b3324, 0.75);
    box(cabinet, [1.2, 0.86, 0.56], [0, 0.45, 0], cabinetWood, 0.02);
    box(cabinet, [1.28, 0.05, 0.62], [0, 0.905, 0], cabinetDark, 0.015);
    box(cabinet, [1.18, 0.06, 0.54], [0, 0.03, 0], cabinetDark, 0.01);
    for (const x of [-0.29, 0.29]) {
      box(cabinet, [0.54, 0.72, 0.02], [x, 0.47, 0.285], cabinetWood, 0.01);
      box(cabinet, [0.42, 0.58, 0.015], [x, 0.47, 0.297], cabinetDark, 0.006);
      box(cabinet, [0.022, 0.13, 0.03], [x + (x < 0 ? 0.2 : -0.2), 0.5, 0.31], metal, 0.008);
    }
    // Papers and a box on top: what is burning.
    box(cabinet, [0.34, 0.2, 0.28], [-0.25, 1.03, -0.02], std(0x8a6d4c, 0.9), 0.01);
    box(cabinet, [0.4, 0.06, 0.3], [0.2, 0.96, 0.02], std(0xcfc8b6, 0.95), 0.005);

    const soot = mesh(fireGroup, new T.PlaneGeometry(2.2, 2.6), new T.MeshBasicMaterial({
      map: radial([[0, 'rgba(0,0,0,0.9)'], [0.55, 'rgba(0,0,0,0.45)'], [1, 'rgba(0,0,0,0)']]),
      transparent: true, opacity: 0, depthWrite: false
    }), [3.3, 1.85, BACK + 0.036], { cast: false, receive: false });

    const flameVertex = `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`;
    const flameFragment = `
      varying vec2 vUv;
      uniform float uTime;
      uniform float uIntensity;
      uniform float uSeed;
      float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
      float noise(vec2 p) {
        vec2 i = floor(p), f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
      }
      float fbm(vec2 p) {
        float v = 0.0, a = 0.5;
        for (int i = 0; i < 5; i++) { v += a * noise(p); p = p * 2.03 + vec2(1.7, 9.2); a *= 0.5; }
        return v;
      }
      void main() {
        float k = max(uIntensity, 0.001);
        float h = vUv.y / k;
        float t = uTime * 1.8;
        float n = fbm(vec2(vUv.x * 3.0 + uSeed, vUv.y * 2.6 - t));
        float n2 = fbm(vec2(vUv.x * 6.5 - uSeed, vUv.y * 5.0 - t * 1.7));
        float x = abs(vUv.x - 0.5 + (n - 0.5) * 0.34 * h);
        float width = mix(0.36, 0.0, pow(clamp(h, 0.0, 1.0), 0.75)) + 0.025;
        float body = smoothstep(width, width * 0.2, x);
        float top = 1.0 - smoothstep(0.42, 1.0, h + (n2 - 0.5) * 0.6);
        float shape = body * top * smoothstep(0.0, 0.07, vUv.y);
        float core = smoothstep(width * 0.6, 0.0, x) * (1.0 - smoothstep(0.08, 0.6, h + (n2 - 0.5) * 0.3));
        vec3 color = mix(vec3(0.78, 0.13, 0.02), vec3(1.0, 0.56, 0.09), clamp(shape * 1.5, 0.0, 1.0));
        color = mix(color, vec3(1.0, 0.93, 0.66), core);
        float alpha = clamp(shape * 1.35, 0.0, 1.0) * smoothstep(0.0, 0.12, uIntensity);
        gl_FragColor = vec4(color, alpha);
      }`;
    const flameBase = V(3.3, 0.93, BACK + 0.36);
    const flames = [
      { x: -0.05, z: 0.0, w: 1.15, h: 1.5, seed: 0.0, k: 1.0 },
      { x: -0.3, z: 0.06, w: 0.75, h: 1.1, seed: 3.7, k: 0.9 },
      { x: 0.25, z: 0.08, w: 0.7, h: 1.0, seed: 7.3, k: 0.85 }
    ].map((spec) => {
      const geometry = new T.PlaneGeometry(1, 1);
      geometry.translate(0, 0.5, 0);
      const material = new T.ShaderMaterial({
        vertexShader: flameVertex,
        fragmentShader: flameFragment,
        uniforms: { uTime: { value: 0 }, uIntensity: { value: 0 }, uSeed: { value: spec.seed } },
        transparent: true,
        depthWrite: false,
        blending: T.AdditiveBlending,
        side: T.DoubleSide
      });
      const item = mesh(fireGroup, geometry, material, [flameBase.x + spec.x, flameBase.y, flameBase.z + spec.z], { cast: false, receive: false });
      item.renderOrder = 3;
      return { ...spec, item, material };
    });

    const glowMat = new T.SpriteMaterial({ map: radial([[0, 'rgba(255,170,90,1)'], [0.4, 'rgba(255,110,40,0.45)'], [1, 'rgba(255,80,20,0)']]),
      transparent: true, opacity: 0, blending: T.AdditiveBlending, depthWrite: false, toneMapped: false });
    const glow = new T.Sprite(glowMat);
    glow.position.set(flameBase.x, flameBase.y + 0.45, flameBase.z + 0.1);
    glow.scale.set(3.2, 2.6, 1);
    fireGroup.add(glow);

    const smokeMap = radial([[0, 'rgba(255,255,255,0.95)'], [0.5, 'rgba(255,255,255,0.5)'], [1, 'rgba(255,255,255,0)']]);
    const smoke = Array.from({ length: 34 }, (_, index) => {
      const material = new T.SpriteMaterial({ map: smokeMap, color: 0x4a4f55, transparent: true, opacity: 0, depthWrite: false });
      material.rotation = index * 1.3;
      const sprite = new T.Sprite(material);
      fireGroup.add(sprite);
      return { sprite, material, seed: rand(), lane: rand() * 2 - 1 };
    });
    const emberMat = new T.SpriteMaterial({ map: radial([[0, 'rgba(255,230,160,1)'], [1, 'rgba(255,120,40,0)']]),
      transparent: true, blending: T.AdditiveBlending, depthWrite: false, toneMapped: false });
    const embers = Array.from({ length: 16 }, () => {
      const sprite = new T.Sprite(emberMat);
      fireGroup.add(sprite);
      return { sprite, seed: rand(), lane: rand() * 2 - 1 };
    });
    const fireLight = new T.PointLight(0xff7a33, 0, 0, 2);
    fireLight.position.set(flameBase.x - 0.1, flameBase.y + 0.55, flameBase.z + 0.55);
    fireGroup.add(fireLight);
    const fireFrame = detectionFrame(fireGroup, 1.75, 2.55, [3.3, 1.42, BACK + 0.7], label('ПОЖАР / 204'));

    function updateFire(p) {
      const flame = at(TL.flames, p);
      const warmth = at(TL.warmth, p);
      const smokeAmount = TL.smoke.reduce((sum, range) => sum + at(range, p), 0) / TL.smoke.length;
      const flicker = 0.84 + 0.09 * Math.sin(clock * 17.3) + 0.07 * Math.sin(clock * 7.9 + 1.3);
      for (const item of flames) {
        item.item.visible = flame > 0.002;
        item.material.uniforms.uTime.value = clock + item.seed;
        item.material.uniforms.uIntensity.value = flame * item.k;
        item.item.scale.set(item.w * (0.55 + 0.45 * flame), item.h, 1);
        item.item.rotation.y = Math.atan2(camera.position.x - item.item.position.x, camera.position.z - item.item.position.z);
      }
      glowMat.opacity = warmth * 0.55 * flicker;
      glow.visible = warmth > 0.002;
      fireLight.intensity = warmth * flicker * 11;
      soot.material.opacity = smokeAmount * 0.75;

      for (const puff of smoke) {
        const t = (clock * 0.085 + puff.seed) % 1;
        const rise = 0.55 + t * 2.3;
        const y = Math.min(flameBase.y + rise, H - 0.22);
        const spread = Math.max(0, flameBase.y + rise - (H - 0.22));
        const size = 0.35 + t * 1.25 + spread * 0.8;
        puff.sprite.position.set(
          flameBase.x + puff.lane * (0.12 + t * 0.45 + spread * 1.4) + Math.sin(clock * 0.7 + puff.seed * 9) * 0.08,
          y,
          flameBase.z + 0.15 + Math.abs(puff.lane) * spread * 0.9 + t * 0.2
        );
        puff.sprite.scale.set(size, size, size);
        puff.material.opacity = smokeAmount * Math.pow(Math.sin(Math.PI * t), 0.8) * 0.6;
        puff.sprite.visible = puff.material.opacity > 0.003;
        puff.material.color.setRGB(0.062 + 0.08 * (1 - t) * flame, 0.062 + 0.03 * (1 - t) * flame, 0.068);
      }
      for (const ember of embers) {
        const t = (clock * 0.5 + ember.seed) % 1;
        ember.sprite.visible = flame > 0.05;
        ember.sprite.position.set(
          flameBase.x + ember.lane * 0.45 + Math.sin(clock * 3 + ember.seed * 20) * 0.08 * t,
          flameBase.y + 0.2 + t * 1.7 * flame,
          flameBase.z + 0.1 + ember.lane * 0.1
        );
        const size = 0.035 * (1 - t) * flame;
        ember.sprite.scale.set(size, size, size);
      }
    }

    // ---------- dust in the moonlight ----------
    const DUST = 170;
    const dustBase = Array.from({ length: DUST }, () => [-3.9 + rand() * 3.6, 0.2 + rand() * 2.7, -3.7 + rand() * 4.4, rand() * 6.28, 0.4 + rand()]);
    const dustGeometry = new T.BufferGeometry();
    dustGeometry.setAttribute('position', new T.Float32BufferAttribute(new Float32Array(DUST * 3), 3));
    const dustMat = new T.PointsMaterial({ size: 0.022, map: radial([[0, 'rgba(255,255,255,1)'], [1, 'rgba(255,255,255,0)']]),
      color: 0xbcd8e8, transparent: true, opacity: 0, depthWrite: false, blending: T.AdditiveBlending });
    const dust = new T.Points(dustGeometry, dustMat);
    room.add(dust);
    function updateDust(amount) {
      dust.visible = amount > 0.01;
      if (!dust.visible) return;
      dustMat.opacity = 0.55 * amount;
      const positions = dustGeometry.attributes.position;
      dustBase.forEach(([x, y, z, phase, speed], index) => {
        const lifted = 0.2 + ((y - 0.2 + clock * 0.035 * speed) % 2.7);
        positions.setXYZ(index, x + Math.sin(clock * 0.21 * speed + phase) * 0.25, lifted, z + Math.cos(clock * 0.17 * speed + phase) * 0.25);
      });
      positions.needsUpdate = true;
    }

    // ---------- outside: the campus at night ----------
    // A stylised take on the university building: a low drum in front with
    // green and white panels and a glass dome, a green tower drum behind it
    // with curved balconies, two blue glass towers with spires, and cream
    // wings with stacked round bays. Room 204 sits on the second floor of
    // the low drum; its window is a real hole in the facade.
    const GY = -3.6;
    const DRUM = { r: 16, cz: FRONT + 0.9 - 16, th0: -52 * Math.PI / 180, thL: 104 * Math.PI / 180, y0: -0.6, y1: 7.2 };
    const outside = group(scene);
    const outdoor = (parent, geometry, material, position = [0, 0, 0], options = {}) =>
      mesh(parent, geometry, material, position, { ...options, cast: false, receive: false });
    const outRand = seeded(2026);
    const arcLength = DRUM.r * DRUM.thL;
    const arcOf = (x) => (Math.asin(x / DRUM.r) - DRUM.th0) * DRUM.r;
    const entryArc = arcOf((ENTRY.x0 + ENTRY.x1) / 2);
    const STRIP = 1.6;
    const FLOOR = 3.3, TOP = GY + 33;

    function windowGrid(width, height, cols, rows, draw) {
      return [texture(width, height, (g, w, h) => draw(g, w, h, cols, rows, false)),
        texture(width, height, (g, w, h) => draw(g, w, h, cols, rows, true))];
    }

    // Front drum: colour, emission (lit windows, floodlights) and an alpha
    // map with the hole of room 204's window. Green panels carry windows,
    // white panels between them are blind, as on the real facade.
    const FW = 4096, FH = 1024;
    const fx = (arc) => arc / arcLength * FW;
    const fy = (y) => (DRUM.y1 - y) / (DRUM.y1 - DRUM.y0) * FH;
    const windowRows = [[1.3, 2.65], [4.6, 5.95]];
    const strips = [];
    const firstStrip = entryArc - STRIP / 2 - STRIP * 2 * Math.ceil(entryArc / (STRIP * 2));
    for (let arc = firstStrip; arc < arcLength; arc += STRIP) strips.push(arc);
    const glazed = (index) => index % 2 === 0;
    const lit = strips.map(() => windowRows.map(() => outRand()));
    const facadeMap = texture(FW, FH, (g) => {
      g.fillStyle = '#d8d4c6';
      g.fillRect(0, 0, FW, FH);
      strips.forEach((arc, index) => {
        const x = fx(arc), w = fx(STRIP);
        if (glazed(index)) {
          const panel = g.createLinearGradient(x, 0, x + w, 0);
          panel.addColorStop(0, '#7f9a84');
          panel.addColorStop(0.5, '#93ad96');
          panel.addColorStop(1, '#7a947e');
          g.fillStyle = panel;
          g.fillRect(x, fy(6.75), w, fy(-0.35) - fy(6.75));
          g.fillStyle = 'rgba(0,0,0,0.12)';
          for (let y = 0.2; y < 6.7; y += 0.9) g.fillRect(x, fy(y), w, 2);
          for (const [y0, y1] of windowRows) {
            const wx = fx(arc + 0.14), ww = fx(STRIP - 0.28), top = fy(y1), height = fy(y0) - fy(y1);
            const glass = g.createLinearGradient(0, top, 0, top + height);
            glass.addColorStop(0, '#132430');
            glass.addColorStop(1, '#22404f');
            g.fillStyle = glass;
            g.fillRect(wx, top, ww, height);
            g.fillStyle = 'rgba(170,210,225,0.08)';
            g.beginPath();
            g.moveTo(wx + ww * 0.15, top);
            g.lineTo(wx + ww * 0.45, top);
            g.lineTo(wx + ww * 0.2, top + height);
            g.lineTo(wx - ww * 0.1, top + height);
            g.fill();
            g.strokeStyle = '#d9ddd6';
            g.lineWidth = 5;
            g.strokeRect(wx, top, ww, height);
            g.lineWidth = 3;
            g.beginPath();
            g.moveTo(wx + ww / 2, top);
            g.lineTo(wx + ww / 2, top + height);
            g.stroke();
          }
        } else {
          // Blind white panel with a soft edge, so it reads as a pilaster.
          const panel = g.createLinearGradient(x, 0, x + w, 0);
          panel.addColorStop(0, '#c3bfb1');
          panel.addColorStop(0.2, '#e4e0d2');
          panel.addColorStop(1, '#cfcbbd');
          g.fillStyle = panel;
          g.fillRect(x, fy(6.75), w, fy(-0.35) - fy(6.75));
        }
        g.fillStyle = 'rgba(0,0,0,0.35)';
        g.fillRect(x, fy(6.75), 3, fy(-0.35) - fy(6.75));
      });
      g.fillStyle = '#e6e4da';
      g.fillRect(0, fy(3.75), FW, fy(3.35) - fy(3.75));
      g.fillRect(0, fy(7.2), FW, fy(6.75) - fy(7.2));
      g.fillStyle = '#2b3338';
      g.fillRect(0, fy(-0.35), FW, fy(-0.6) - fy(-0.35));
    });
    const facadeGlow = texture(FW, FH, (g) => {
      g.fillStyle = '#000';
      g.fillRect(0, 0, FW, FH);
      strips.forEach((arc, index) => {
        if (glazed(index)) windowRows.forEach(([y0, y1], row) => {
          const chance = lit[index][row];
          if (chance > 0.62) {
            g.fillStyle = chance > 0.88 ? 'rgba(160,195,235,0.55)' : 'rgba(255,196,120,0.75)';
            g.fillRect(fx(arc + 0.14), fy(y1), fx(STRIP - 0.28), fy(y0) - fy(y1));
          }
        });
        // Floodlights wash up the white pilasters.
        if (!glazed(index)) {
          const cx = fx(arc + STRIP / 2), base = fy(-0.35);
          const light = g.createRadialGradient(cx, base, 0, cx, base, fy(-0.35) - fy(4.2));
          light.addColorStop(0, 'rgba(255,214,165,0.5)');
          light.addColorStop(1, 'rgba(255,214,165,0)');
          g.fillStyle = light;
          g.fillRect(fx(arc), fy(4.2), fx(STRIP), base - fy(4.2));
        }
      });
    });
    const facadeAlpha = texture(FW, FH, (g) => {
      g.fillStyle = '#fff';
      g.fillRect(0, 0, FW, FH);
      g.fillStyle = '#000';
      g.fillRect(fx(entryArc - (ENTRY.x1 - ENTRY.x0) / 2), fy(ENTRY.y1), fx(ENTRY.x1 - ENTRY.x0), fy(ENTRY.y0) - fy(ENTRY.y1));
    });
    facadeAlpha.colorSpace = T.NoColorSpace;
    const drumGeometry = (radius, height, open = true) =>
      new T.CylinderGeometry(radius, radius, height, 192, 1, open, DRUM.th0, DRUM.thL);
    outdoor(outside, drumGeometry(DRUM.r, DRUM.y1 - DRUM.y0), new T.MeshStandardMaterial({
      map: facadeMap, emissiveMap: facadeGlow, emissive: 0xffffff, alphaMap: facadeAlpha, alphaTest: 0.5, roughness: 0.8
    }), [0, (DRUM.y0 + DRUM.y1) / 2, DRUM.cz]);
    const white = std(0xdcdcd4, 0.6);
    // Roof slab (closed, so the drum reads solid from above), LED line, rail.
    outdoor(outside, drumGeometry(DRUM.r + 0.15, 0.4, false), white, [0, DRUM.y1 + 0.2, DRUM.cz]);
    outdoor(outside, drumGeometry(DRUM.r + 0.17, 0.05), new T.MeshBasicMaterial({ color: 0x5fe0cf, toneMapped: false }),
      [0, DRUM.y1 + 0.02, DRUM.cz]);
    const railMat = new T.MeshStandardMaterial({ color: 0x9cc9cf, transparent: true, opacity: 0.4, roughness: 0.1, metalness: 0.2,
      side: T.DoubleSide, depthWrite: false, emissive: 0x16323a });
    outdoor(outside, drumGeometry(DRUM.r - 0.2, 0.9), railMat, [0, DRUM.y1 + 0.85, DRUM.cz]);
    outdoor(outside, new T.CylinderGeometry(DRUM.r + 0.02, DRUM.r - 0.7, 0.03, 192, 1, true, DRUM.th0, DRUM.thL),
      std(0x1a2127, 0.9, { side: T.DoubleSide }), [0, DRUM.y0, DRUM.cz]);
    // Close the drum's ends so it never looks hollow from the side.
    for (const angle of [DRUM.th0, DRUM.th0 + DRUM.thL]) {
      outdoor(outside, new T.BoxGeometry(0.3, DRUM.y1 - GY, DRUM.r), white,
        [Math.sin(angle) * DRUM.r / 2, (GY + DRUM.y1) / 2, DRUM.cz + Math.cos(angle) * DRUM.r / 2], { rotation: [0, angle, 0] });
    }

    // Glass dome over the atrium, warm inside.
    const domeGeometry = new T.SphereGeometry(6.2, 18, 5, 0, Math.PI * 2, 0, Math.PI / 2);
    const dome = group(outside, [0, DRUM.y1 + 0.4, -2.2]);
    dome.scale.set(1, 0.5, 1);
    outdoor(dome, domeGeometry, std(0x31515e, 0.08, { flatShading: true, metalness: 0.5, emissive: 0x4a3418,
      transparent: true, opacity: 0.85 }));
    dome.add(new T.LineSegments(new T.EdgesGeometry(domeGeometry, 1),
      new T.LineBasicMaterial({ color: 0xe8ece6, transparent: true, opacity: 0.55 })));
    outdoor(outside, new T.CylinderGeometry(6.45, 6.45, 0.7, 48, 1, true), railMat, [0, DRUM.y1 + 0.75, -2.2]);

    // Glazed ground floor with a warm lobby behind it.
    const [lobbyMap, lobbyGlow] = windowGrid(2048, 256, 0, 0, (g, w, h, cols, rows, glow) => {
      const gradient = g.createLinearGradient(0, 0, 0, h);
      gradient.addColorStop(0, glow ? '#3a2a18' : '#14202a');
      gradient.addColorStop(1, glow ? '#a2733e' : '#1d2d38');
      g.fillStyle = gradient;
      g.fillRect(0, 0, w, h);
      if (glow) {
        for (let i = 0; i < 9; i++) {
          const x = (i + 0.5) * w / 9;
          const pool = g.createRadialGradient(x, h * 0.35, 0, x, h * 0.35, w / 14);
          pool.addColorStop(0, 'rgba(255,214,150,0.6)');
          pool.addColorStop(1, 'rgba(255,214,150,0)');
          g.fillStyle = pool;
          g.fillRect(x - w / 14, 0, w / 7, h);
        }
      }
      g.fillStyle = glow ? '#000' : '#2c3a42';
      for (let x = 0; x < w; x += w / (arcLength / STRIP)) g.fillRect(x, 0, 6, h);
      g.fillRect(0, h * 0.22, w, 5);
    });
    outdoor(outside, new T.CylinderGeometry(DRUM.r - 0.7, DRUM.r - 0.7, DRUM.y0 - GY, 160, 1, true, DRUM.th0, DRUM.thL),
      std(0xffffff, 0.15, { map: lobbyMap, emissiveMap: lobbyGlow, emissive: 0xffffff, metalness: 0.2 }),
      [0, (GY + DRUM.y0) / 2, DRUM.cz]);

    // Room 204's window: a reveal through the wall and a pane that fades as
    // the camera comes close.
    const entryX = (ENTRY.x0 + ENTRY.x1) / 2, entryW = ENTRY.x1 - ENTRY.x0, entryH = ENTRY.y1 - ENTRY.y0;
    const facadeZ = DRUM.cz + Math.sqrt(DRUM.r * DRUM.r - entryX * entryX);
    const revealDepth = facadeZ + 0.05 - (FRONT + 0.1), revealZ = (facadeZ + 0.05 + FRONT + 0.1) / 2;
    const revealMat = std(0xb8b4a8, 0.8);
    outdoor(outside, new T.BoxGeometry(0.06, entryH, revealDepth), revealMat, [ENTRY.x0 - 0.03, (ENTRY.y0 + ENTRY.y1) / 2, revealZ]);
    outdoor(outside, new T.BoxGeometry(0.06, entryH, revealDepth), revealMat, [ENTRY.x1 + 0.03, (ENTRY.y0 + ENTRY.y1) / 2, revealZ]);
    outdoor(outside, new T.BoxGeometry(entryW + 0.12, 0.06, revealDepth), revealMat, [entryX, ENTRY.y0 - 0.03, revealZ]);
    outdoor(outside, new T.BoxGeometry(entryW + 0.12, 0.06, revealDepth), revealMat, [entryX, ENTRY.y1 + 0.03, revealZ]);
    const paneMat = new T.MeshStandardMaterial({ color: 0x9cc4d6, transparent: true, opacity: 0.3, roughness: 0.05,
      metalness: 0.4, depthWrite: false, emissive: 0x0d1d26 });
    const pane = mesh(room, new T.PlaneGeometry(entryW, entryH), paneMat, [entryX, (ENTRY.y0 + ENTRY.y1) / 2, facadeZ - 0.02],
      { rotation: [0, Math.asin(entryX / DRUM.r), 0], cast: false, receive: false });

    // Facade textures for the tall parts: punched windows on cream, the
    // right wing with green bands, the green tower drum.
    function facadeTexture(width, height, cols, rows, { wall, chanceLit, glass = '#18262f', bands = null, frame = null }) {
      return windowGrid(width, height, cols, rows, (g, w, h, columns, floors, glow) => {
        g.fillStyle = glow ? '#000' : wall;
        g.fillRect(0, 0, w, h);
        const cw = w / columns, rh = h / floors;
        for (let row = 0; row < floors; row++) {
          if (bands && !glow) {
            g.fillStyle = bands;
            g.fillRect(0, row * rh + rh * 0.8, w, rh * 0.1);
          }
          for (let col = 0; col < columns; col++) {
            const x = col * cw + cw * 0.16, y = row * rh + rh * 0.24, ww = cw * 0.68, wh = rh * 0.46;
            const roll = outRand();
            if (glow) {
              if (roll < chanceLit) {
                g.fillStyle = roll < chanceLit * 0.3 ? 'rgba(165,200,240,0.6)' : 'rgba(255,200,125,0.8)';
                g.fillRect(x, y, ww, wh);
              }
            } else {
              g.fillStyle = glass;
              g.fillRect(x, y, ww, wh);
              g.fillStyle = 'rgba(160,200,215,0.08)';
              g.fillRect(x, y, ww * 0.35, wh);
              if (frame) {
                g.strokeStyle = frame;
                g.lineWidth = 3;
                g.strokeRect(x, y, ww, wh);
              }
            }
          }
        }
        if (bands && !glow) {
          g.fillStyle = bands;
          g.fillRect(0, 0, w * 0.035, h);
          g.fillRect(w * 0.965, 0, w * 0.035, h);
        }
      });
    }
    const roofMat = std(0x2a3036, 0.9);
    const boxWith = (map, glow) => {
      const material = std(0xffffff, 0.85, { map, emissiveMap: glow, emissive: 0xffffff });
      return [material, material, roofMat, roofMat, material, material];
    };

    // Central cream slab and the sign on its roof.
    const [slabMap, slabGlow] = facadeTexture(1024, 1536, 16, 10, { wall: '#d4cdb8', chanceLit: 0.2 });
    outdoor(outside, new T.BoxGeometry(21, TOP - GY, 13), boxWith(slabMap, slabGlow), [0, (GY + TOP) / 2, -18.5]);
    const signMap = texture(1024, 128, (g, w, h) => {
      g.font = '600 86px "Segoe UI", Arial, sans-serif';
      g.textAlign = 'center';
      g.textBaseline = 'middle';
      g.shadowColor = 'rgba(160,230,255,0.9)';
      g.shadowBlur = 14;
      g.fillStyle = '#eef8ff';
      g.fillText('УНИВЕРСИТЕТ', w / 2, h / 2 + 4);
    });
    outdoor(outside, new T.PlaneGeometry(14, 1.8), new T.MeshBasicMaterial({ map: signMap, transparent: true, toneMapped: false, depthWrite: false }),
      [0, TOP + 3.1, -12.6]);
    outdoor(outside, new T.BoxGeometry(14.4, 0.12, 0.12), metal, [0, TOP + 2.15, -12.7]);
    for (const x of [-6, -2, 2, 6]) outdoor(outside, new T.BoxGeometry(0.1, 2.2, 0.1), metal, [x, TOP + 1.1, -12.7]);
    for (const [x, z, height] of [[-6, -20, 3.2], [-4.6, -21.5, 2.2], [7.5, -22, 2.6]]) {
      outdoor(outside, new T.CylinderGeometry(0.06, 0.08, height, 8), metal, [x, TOP + height / 2, z]);
    }

    // Green tower drum with curved balconies stacked on both sides.
    const [greenMap, greenGlow] = facadeTexture(1536, 1024, 18, 7,
      { wall: '#a3b6a0', chanceLit: 0.24, glass: '#1a2a30', bands: '#8a9e88', frame: '#d6ddd2' });
    const greenTop = TOP - FLOOR, greenH = greenTop - DRUM.y1;
    outdoor(outside, new T.CylinderGeometry(6.8, 6.8, greenH, 64, 1, true, -1.95, 3.9),
      std(0xffffff, 0.75, { map: greenMap, emissiveMap: greenGlow, emissive: 0xffffff }), [0, DRUM.y1 + greenH / 2, -11.6]);
    outdoor(outside, new T.CylinderGeometry(7.05, 7.05, 0.6, 64, 1, false, -1.95, 3.9), white, [0, greenTop + 0.3, -11.6]);
    const balconyGlass = new T.MeshStandardMaterial({ color: 0xa9cdd4, transparent: true, opacity: 0.45, roughness: 0.1,
      metalness: 0.2, side: T.DoubleSide, depthWrite: false, emissive: 0x1a3036 });
    for (const side of [-1, 1]) {
      for (let floor = 0; floor < 6; floor++) {
        const y = DRUM.y1 + 1.2 + floor * FLOOR;
        const spot = [side * 7.4, y, -7.2];
        const rotation = [0, side * 0.55, 0];
        outdoor(outside, new T.CylinderGeometry(1.6, 1.6, 0.26, 24, 1, false, -Math.PI / 2, Math.PI), white, spot, { rotation });
        outdoor(outside, new T.CylinderGeometry(1.58, 1.58, 0.9, 24, 1, true, -Math.PI / 2, Math.PI), balconyGlass,
          [spot[0], y + 0.58, spot[2]], { rotation });
      }
    }

    // Blue glass towers with white crowns and spires.
    const [glassMap, glassGlow] = windowGrid(512, 1024, 8, 26, (g, w, h, cols, rows, glow) => {
      const gradient = g.createLinearGradient(0, 0, w, 0);
      gradient.addColorStop(0, glow ? '#000' : '#1f5784');
      gradient.addColorStop(0.5, glow ? '#04121c' : '#4a9bcc');
      gradient.addColorStop(1, glow ? '#000' : '#1b4a74');
      g.fillStyle = gradient;
      g.fillRect(0, 0, w, h);
      for (let row = 0; row < rows; row++) {
        if (glow && outRand() < 0.32) {
          g.fillStyle = outRand() < 0.5 ? 'rgba(120,190,255,0.35)' : 'rgba(255,205,140,0.4)';
          g.fillRect(0, row * h / rows + 4, w, h / rows - 8);
        }
        if (!glow) {
          g.fillStyle = 'rgba(215,230,238,0.6)';
          g.fillRect(0, row * h / rows, w, 3);
        }
      }
      if (!glow) for (let col = 0; col < cols; col++) {
        g.fillStyle = 'rgba(200,215,225,0.4)';
        g.fillRect(col * w / cols, 0, 2, h);
      }
    });
    glassMap.wrapS = glassGlow.wrapS = T.RepeatWrapping;
    glassMap.repeat.x = glassGlow.repeat.x = 2;
    const glassMat = std(0xffffff, 0.12, { map: glassMap, emissiveMap: glassGlow, emissive: 0xffffff, metalness: 0.5 });
    const spireMat = std(0x5f9a7a, 0.4, { metalness: 0.3 });
    const glassTop = TOP + 2;
    for (const x of [-11.8, 11.8]) {
      outdoor(outside, new T.CylinderGeometry(3.1, 3.1, glassTop - GY, 48, 1, false), glassMat, [x, (glassTop + GY) / 2, -8.5]);
      outdoor(outside, new T.CylinderGeometry(3.35, 3.35, 1.3, 48), white, [x, glassTop + 0.65, -8.5]);
      outdoor(outside, new T.CylinderGeometry(2.9, 3.2, 0.4, 48), white, [x, glassTop + 1.5, -8.5]);
      outdoor(outside, new T.ConeGeometry(0.16, 4, 8), spireMat, [x, glassTop + 3.6, -8.5]);
      for (let floor = 3; floor < 10; floor += 3) {
        outdoor(outside, new T.CylinderGeometry(3.16, 3.16, 0.22, 48, 1, true), white, [x, GY + floor * FLOOR, -8.5]);
      }
    }

    // Cream wings with stacked round glass bays; the right one is banded green.
    const bayGlass = new T.MeshStandardMaterial({ color: 0x8fc3d2, roughness: 0.08, metalness: 0.3, emissive: 0x10262e, transparent: true, opacity: 0.55 });
    const bayLit = new T.MeshStandardMaterial({ color: 0x8fc3d2, roughness: 0.08, metalness: 0.3, emissive: 0x6a5232, transparent: true, opacity: 0.7 });
    function bays(x, z, radius, floors, rotationY = 0) {
      for (let floor = 0; floor < floors; floor++) {
        const y = GY + 1.2 + floor * FLOOR;
        outdoor(outside, new T.CylinderGeometry(radius + 0.2, radius + 0.2, 0.3, 32, 1, false, -Math.PI / 2, Math.PI), white,
          [x, y, z], { rotation: [0, rotationY, 0] });
        outdoor(outside, new T.CylinderGeometry(radius, radius, FLOOR - 1.4, 32, 1, true, -Math.PI / 2, Math.PI),
          outRand() < 0.15 ? bayLit : bayGlass, [x, y + 0.7, z], { rotation: [0, rotationY, 0] });
      }
    }
    const [leftMap, leftGlow] = facadeTexture(1024, 1024, 12, 8, { wall: '#d8d1bd', chanceLit: 0.22 });
    outdoor(outside, new T.BoxGeometry(9.5, 28, 11), boxWith(leftMap, leftGlow), [-19.6, GY + 14, -12.5]);
    bays(-17.4, -7, 1.5, 8);
    const [rightMap, rightGlow] = facadeTexture(1024, 1280, 11, 10, { wall: '#ddd6c2', chanceLit: 0.24, bands: '#6f9a78' });
    outdoor(outside, new T.BoxGeometry(9.5, TOP - GY, 13), boxWith(rightMap, rightGlow), [19.6, (GY + TOP) / 2, -11.5]);
    bays(16.9, -5, 1.6, 10);
    outdoor(outside, new T.ConeGeometry(0.12, 2.6, 8), spireMat, [23.8, TOP + 1.3, -5.2]);
    // A plain low neighbour on the right.
    const [annexMap, annexGlow] = facadeTexture(512, 256, 10, 2, { wall: '#a9aca6', chanceLit: 0.3 });
    outdoor(outside, new T.BoxGeometry(16, 7, 12), boxWith(annexMap, annexGlow), [34, GY + 3.5, -6]);

    const crownMat = white;

    // Street: asphalt, pavements, kerb, lawn, sign, lamps, trees, a car.
    const asphalt = texture(256, 256, (g, w, h) => {
      g.fillStyle = '#16191c';
      g.fillRect(0, 0, w, h);
      for (let i = 0; i < 2600; i++) {
        const shade = 18 + outRand() * 22;
        g.fillStyle = `rgb(${shade},${shade + 2},${shade + 4})`;
        g.fillRect(outRand() * w, outRand() * h, 1.5, 1.5);
      }
    }, [80, 80]);
    outdoor(outside, new T.PlaneGeometry(500, 500), std(0xffffff, 0.95, { map: asphalt }), [0, GY, 0], { rotation: [-Math.PI / 2, 0, 0] });
    const paving = texture(256, 256, (g, w, h) => {
      g.fillStyle = '#4a4c4c';
      g.fillRect(0, 0, w, h);
      g.strokeStyle = 'rgba(0,0,0,0.35)';
      g.lineWidth = 2;
      for (let i = 0; i <= 4; i++) {
        g.beginPath(); g.moveTo(0, i * h / 4); g.lineTo(w, i * h / 4); g.stroke();
        g.beginPath(); g.moveTo(i * w / 4, 0); g.lineTo(i * w / 4, h); g.stroke();
      }
    }, [70, 26]);
    outdoor(outside, new T.BoxGeometry(140, 0.12, 52), std(0xffffff, 0.9, { map: paving }), [0, GY + 0.06, -14]);
    const farPaving = paving.clone();
    farPaving.repeat.set(70, 3);
    farPaving.needsUpdate = true;
    outdoor(outside, new T.BoxGeometry(140, 0.12, 6), std(0xffffff, 0.9, { map: farPaving }), [0, GY + 0.06, 23]);
    for (const z of [12.05, 19.95]) outdoor(outside, new T.BoxGeometry(140, 0.18, 0.22), std(0x8d8f8c, 0.7), [0, GY + 0.09, z]);
    const dashMat = std(0xd9d6c8, 0.6, { emissive: 0x2a2a26 });
    for (let x = -69; x < 70; x += 6) outdoor(outside, new T.BoxGeometry(3, 0.02, 0.15), dashMat, [x, GY + 0.01, 16]);
    outdoor(outside, new T.BoxGeometry(11, 0.2, 3.6), std(0x1d3322, 0.95), [-9, GY + 0.1, 9.6]);

    const signBoard = texture(512, 300, (g, w, h) => {
      g.fillStyle = '#b3241f';
      g.fillRect(0, 0, w, h);
      g.strokeStyle = '#e9d9c4';
      g.lineWidth = 8;
      g.strokeRect(14, 14, w - 28, h - 28);
      g.fillStyle = '#f3ece0';
      g.font = '600 52px "Segoe UI", Arial, sans-serif';
      g.textAlign = 'center';
      g.fillText('УНИВЕРСИТЕТ', w / 2, h / 2 - 6);
      g.font = '30px "Segoe UI", Arial, sans-serif';
      g.fillText('главный корпус', w / 2, h / 2 + 44);
    });
    const signGroup = group(outside, [-8.2, GY, 10.2]);
    signGroup.rotation.y = 0.25;
    outdoor(signGroup, new T.BoxGeometry(2.3, 1.35, 0.08), [crownMat, crownMat, crownMat, crownMat,
      std(0xffffff, 0.6, { map: signBoard, emissiveMap: signBoard, emissive: 0x6a6a6a }), crownMat], [0, 1.25, 0]);
    for (const x of [-0.9, 0.9]) outdoor(signGroup, new T.BoxGeometry(0.08, 0.6, 0.08), metal, [x, 0.3, 0]);

    const glowMap = radial([[0, 'rgba(255,220,170,1)'], [0.35, 'rgba(255,190,120,0.35)'], [1, 'rgba(255,170,90,0)']]);
    const lampLights = [];
    for (const x of [-19, -7, 7, 21]) {
      const lamp = group(outside, [x, GY, 11.5]);
      outdoor(lamp, new T.CylinderGeometry(0.06, 0.09, 6, 12), metal, [0, 3, 0]);
      outdoor(lamp, new T.BoxGeometry(0.1, 0.08, 1.0), metal, [0, 5.95, -0.45]);
      outdoor(lamp, new T.BoxGeometry(0.42, 0.12, 0.3), std(0x2a3036, 0.4, { emissive: 0xffd9a0, emissiveIntensity: 1.4 }), [0, 5.88, -0.9]);
      const halo = new T.Sprite(new T.SpriteMaterial({ map: glowMap, transparent: true, opacity: 0.8, blending: T.AdditiveBlending, depthWrite: false }));
      halo.position.set(0, 5.75, -0.9);
      halo.scale.set(2.6, 2.6, 1);
      lamp.add(halo);
      if (Math.abs(x) === 7) {
        const light = new T.PointLight(0xffc98f, 0, 16, 1.6);
        light.position.set(x, GY + 5.6, 10.7);
        outside.add(light);
        lampLights.push(light);
      }
    }

    const leafMats = [0x1c3324, 0x22402b, 0x2a4a30, 0x183022].map((color) => std(color, 0.9, { flatShading: true }));
    const barkMat = std(0x3a2c22, 0.9);
    const trees = [[-15.5, 6.5, 1.25], [-20, 2.5, 1.05], [17, 5.5, 1.2], [21.5, 1.5, 1.0], [-24, 8, 1.1], [-28.5, 14, 1.3], [-21, 16, 0.95], [-31, 5, 1.2], [-26, 23, 1.15], [-13, 24, 1.25],
      [12, 24.5, 1.05], [27, 10, 1.1], [33, 15, 1.25], [31, 24, 1.0], [-40, 18, 1.3], [44, 20, 1.2]].map(([x, z, size]) => {
      const tree = group(outside, [x, GY, z]);
      outdoor(tree, new T.CylinderGeometry(0.16 * size, 0.26 * size, 3.4 * size, 8), barkMat, [0, 1.7 * size, 0]);
      const crown = group(tree, [0, 3.2 * size, 0]);
      for (let i = 0; i < 5; i++) {
        const radius = (1.3 + outRand() * 0.9) * size;
        outdoor(crown, new T.IcosahedronGeometry(radius, 1), leafMats[i % leafMats.length],
          [(outRand() - 0.5) * 2.2 * size, (0.6 + outRand() * 2.2) * size, (outRand() - 0.5) * 2.2 * size]);
      }
      return { crown, phase: outRand() * 6.28, speed: 0.6 + outRand() * 0.5 };
    });
    for (let i = 0; i < 26; i++) {
      const angle = DRUM.th0 + 0.06 + (i / 25) * (DRUM.thL - 0.12);
      if (Math.abs(Math.sin(angle) * DRUM.r - entryX) < 1.2 && i % 2) continue;
      const radius = DRUM.r + 0.5 + outRand() * 0.6;
      outdoor(outside, new T.IcosahedronGeometry(0.45 + outRand() * 0.35, 1), leafMats[i % leafMats.length],
        [Math.sin(angle) * radius, GY + 0.35, DRUM.cz + Math.cos(angle) * radius]);
    }

    const car = group(outside, [0, GY, 14.4]);
    outdoor(car, roundedBox([4.3, 0.75, 1.8], 0.18), std(0x2d3e52, 0.35, { metalness: 0.5 }), [0, 0.68, 0]);
    outdoor(car, roundedBox([2.3, 0.6, 1.6], 0.2), std(0x111820, 0.15, { metalness: 0.6 }), [-0.2, 1.3, 0]);
    for (const x of [-1.35, 1.35]) for (const z of [-0.9, 0.9]) {
      outdoor(car, new T.CylinderGeometry(0.36, 0.36, 0.24, 16), std(0x0c0e10, 0.8), [x, 0.36, z], { rotation: [Math.PI / 2, 0, 0] });
    }
    const headMat = new T.SpriteMaterial({ map: glowMap, color: 0xfff2d6, transparent: true, blending: T.AdditiveBlending, depthWrite: false });
    const tailMat = new T.SpriteMaterial({ map: glowMap, color: 0xff3a2a, transparent: true, blending: T.AdditiveBlending, depthWrite: false });
    for (const z of [-0.6, 0.6]) {
      const head = new T.Sprite(headMat);
      head.position.set(2.2, 0.75, z);
      head.scale.set(0.9, 0.9, 1);
      const tail = new T.Sprite(tailMat);
      tail.position.set(-2.2, 0.8, z);
      tail.scale.set(0.45, 0.45, 1);
      car.add(head, tail);
    }

    // Sky: gradient dome, stars, moon, slow clouds.
    const moonDir = V(-0.62, 0.3, -0.73).normalize();
    outdoor(outside, new T.SphereGeometry(300, 32, 16), new T.ShaderMaterial({
      side: T.BackSide, depthWrite: false, fog: false,
      uniforms: { uMoon: { value: moonDir } },
      vertexShader: 'varying vec3 vDir; void main() { vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: `varying vec3 vDir; uniform vec3 uMoon;
        void main() {
          float h = clamp(vDir.y, 0.0, 1.0);
          vec3 color = mix(vec3(0.11, 0.17, 0.24), vec3(0.012, 0.02, 0.045), pow(h, 0.45));
          float m = max(dot(normalize(vDir), uMoon), 0.0);
          color += vec3(0.28, 0.36, 0.44) * pow(m, 60.0) + vec3(0.07, 0.1, 0.14) * pow(m, 5.0);
          gl_FragColor = vec4(color, 1.0);
        }`
    })).renderOrder = -1;
    const starLayers = [0.9, 1.6].map((size) => {
      const positions = [];
      for (let i = 0; i < 600; i++) {
        const theta = outRand() * Math.PI * 2, y = 0.12 + outRand() * 0.88, r = Math.sqrt(1 - y * y);
        positions.push(Math.cos(theta) * r * 280, y * 280, Math.sin(theta) * r * 280);
      }
      const geometry = new T.BufferGeometry();
      geometry.setAttribute('position', new T.Float32BufferAttribute(positions, 3));
      const material = new T.PointsMaterial({ size, sizeAttenuation: false, color: 0xdfe9ff, transparent: true, opacity: 0.8, fog: false, depthWrite: false });
      outside.add(new T.Points(geometry, material));
      return material;
    });
    const moonDisc = new T.Sprite(new T.SpriteMaterial({ map: radial([[0, '#ffffff'], [0.42, '#eef4ff'], [0.5, 'rgba(220,235,255,0.25)'], [1, 'rgba(200,220,255,0)']]),
      fog: false, depthWrite: false }));
    moonDisc.position.copy(moonDir).multiplyScalar(260);
    moonDisc.scale.set(22, 22, 1);
    outside.add(moonDisc);
    const cloudMap = texture(256, 128, (g, w, h) => {
      for (let i = 0; i < 14; i++) {
        const x = w * (0.15 + outRand() * 0.7), y = h * (0.35 + outRand() * 0.35), r = 20 + outRand() * 40;
        const puff = g.createRadialGradient(x, y, 0, x, y, r);
        puff.addColorStop(0, 'rgba(255,255,255,0.55)');
        puff.addColorStop(1, 'rgba(255,255,255,0)');
        g.fillStyle = puff;
        g.fillRect(0, 0, w, h);
      }
    });
    const clouds = Array.from({ length: 7 }, (_, index) => {
      const sprite = new T.Sprite(new T.SpriteMaterial({ map: cloudMap, color: 0x3d4f66, transparent: true, opacity: 0.45, fog: false, depthWrite: false }));
      sprite.scale.set(90 + outRand() * 60, 34 + outRand() * 18, 1);
      outside.add(sprite);
      return { sprite, x: -200 + index * 62, y: 55 + outRand() * 60, z: -170 - outRand() * 60 };
    });

    const skyFill = new T.DirectionalLight(0x9db6d6, 0);
    skyFill.position.set(25, 35, 60);
    scene.add(skyFill);

    function updateOutside(amount) {
      outside.visible = amount > 0.001;
      skyFill.intensity = 0.55 * amount;
      lampLights.forEach((light) => { light.intensity = 26 * amount; });
      if (!outside.visible) return;
      for (const tree of trees) {
        tree.crown.rotation.z = Math.sin(clock * tree.speed + tree.phase) * 0.035;
        tree.crown.rotation.x = Math.cos(clock * tree.speed * 0.8 + tree.phase) * 0.025;
      }
      car.position.x = ((clock * 9 + 60) % 190) - 95;
      starLayers[0].opacity = 0.55 + 0.25 * Math.sin(clock * 1.3);
      starLayers[1].opacity = 0.65 + 0.3 * Math.sin(clock * 0.9 + 2);
      for (const cloud of clouds) {
        cloud.sprite.position.set(((cloud.x + clock * 1.2 + 260) % 520) - 260, cloud.y, cloud.z);
      }
    }

    // ---------- camera path ----------
    const shot = (position, target) => ({ position, target });
    const shots = {
      wide: shot(V(-0.35, 2.3, 5.4), V(0.2, 1.35, -3.3)),
      vandalism: shot(V(-1.0, 2.15, 1.7), V(-0.45, 1.2, -3.6)),
      fire: shot(V(0.9, 1.9, 1.65), V(2.55, 1.35, -3.5)),
      compactVandalism: shot(V(-0.5, 1.85, 0.4), V(-0.05, 1.45, -3.7)),
      compactFire: shot(V(2.05, 1.8, 0.45), V(3.2, 1.35, -3.6))
    };
    // From across the street, up to the window, through it, into the room.
    const flightPath = new T.CatmullRomCurve3([V(-5, 1.0, 54), V(-3.6, 1.8, 32), V(-1.1, 2.45, 18), V(-0.42, 2.3, 10),
      V(entryX, 2.25, facadeZ + 0.9), V(entryX, 2.25, FRONT - 0.2), shots.wide.position.clone()], false, 'centripetal');
    const streetLook = V(-1, 13.5, -6), windowLook = V(entryX, 2.1, 0);
    const position = V(), target = V(), drift = V(), roomLook = V();

    function placeCamera(p, scenario, compact) {
      const s = at(TL.flight, p);
      const u = 1 - Math.pow(1 - s, 2.2);
      flightPath.getPointAt(u, position);
      // Look at the building from afar, at the window on approach, at the board inside.
      roomLook.copy(windowLook).lerp(shots.wide.target, smooth(FRONT + 0.5, shots.wide.position.z, position.z));
      target.copy(streetLook).lerp(roomLook, smooth(34, 9, position.z));
      if (s >= 1) {
        const incident = scenario === 'fire' ? shots.fire : shots.vandalism;
        if (compact) {
          const close = smooth(0.34, 0.46, p);
          const frame = scenario === 'fire' ? shots.compactFire : shots.compactVandalism;
          position.lerp(frame.position, close);
          target.lerp(frame.target, close);
        } else {
          const push = at(TL.push, p) * 0.62;
          position.lerp(incident.position, push);
          target.lerp(incident.target, push);
        }
      }
      // The establishing shot breathes; the room shot is handheld.
      const street = 1 - s;
      drift.set(Math.sin(clock * 0.12) * 1.4 * street + Math.sin(clock * 0.31) * 0.03, Math.sin(clock * 0.23 + 1) * (0.02 + 0.3 * street), 0);
      camera.position.copy(position).add(drift);
      const roll = 0.045 * Math.sin(Math.PI * u);
      camera.up.set(Math.sin(roll), Math.cos(roll), 0);
      camera.lookAt(target);
      // A touch wider as it passes the window: a sense of speed.
      const pass = Math.exp(-Math.pow((position.z - facadeZ) / 1.8, 2));
      const fov = 40 + 9 * pass + 6 * street;
      if (Math.abs(camera.fov - fov) > 0.01) {
        camera.fov = fov;
        camera.updateProjectionMatrix();
      }
      return { s, inside: smooth(facadeZ + 1.5, FRONT - 0.3, position.z), distanceToPane: Math.abs(position.z - facadeZ) };
    }

    // ---------- frame ----------
    const boardCenter = V(board.x, board.y - 0.1, BACK), cabinetCenter = V(3.3, 1.2, BACK + 0.35);
    renderFrame = function () {
      const { progress: p, scenario, compact } = state;
      const vandalism = scenario === 'vandalism';
      const breath = Math.sin(clock * 1.7);
      const view = placeCamera(p, scenario, compact);

      // Outside until the camera is through the window.
      updateOutside(1 - view.inside);
      // Night outside: dim fill so lit windows and floodlights carry the shot.
      hemi.intensity = 0.5 + 1.2 * view.inside;
      front.intensity = 0.12 + 0.73 * view.inside;
      scene.fog.near = 60 + (11 - 60) * view.inside;
      scene.fog.far = 260 + (24 - 260) * view.inside;
      paneMat.opacity = 0.3 * smooth(0.4, 3.5, view.distanceToPane);
      pane.visible = paneMat.opacity > 0.003;
      updateDust(view.inside);

      aimCctv(p, vandalism ? boardCenter : cabinetCenter);
      const seen = at(TL.coneIn, p);
      coneMat.opacity = 0.05 * seen;
      edgeMat.opacity = 0.6 * seen;
      cone.visible = edges.visible = seen > 0.002;
      const alarm = p >= TL.alarm;
      led.color.setHex(alarm ? (Math.sin(clock * 8) > -0.3 ? 0xff4136 : 0x4a120f) : (Math.sin(clock * 2) > 0.6 ? 0x7fdc8a : 0x3f7a49));

      vandalGroup.visible = vandalism;
      for (const sprite of mist) if (!vandalism) sprite.visible = false;
      if (vandalism) updateVandal(p, breath);
      fireGroup.visible = !vandalism;
      if (!vandalism) updateFire(p);

      const detected = at(TL.detect, p);
      bracketMat.opacity = detected;
      vandalFrame.visible = vandalism && detected > 0.002;
      fireFrame.visible = !vandalism && detected > 0.002;
      for (const frame of [vandalFrame, fireFrame]) {
        const { labelMat, scan, height } = frame.userData;
        labelMat.opacity = detected;
        frame.scale.setScalar(1 + 0.015 * Math.sin(clock * 4) * detected);
        scan.position.y = (((clock * 0.55) % 1) - 0.5) * height * 0.96;
        scanMat.opacity = 0.55 * detected * (1 - smooth(0.8, 0.9, p) * 0.6);
      }
      renderer.render(scene, camera);
    };

    resize = function () {
      const width = Math.max(1, host.clientWidth), height = Math.max(1, host.clientHeight);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
      renderer.setSize(width, height, false);
    };

    resize();
    renderFrame();
    if (stopped) return;
    host.dataset.ready = 'true';
    stage?.classList.add('is-3d');
    document.documentElement.classList.add('scene-3d-ready');
    if (typeof ResizeObserver === 'function') {
      resizeObserver = new ResizeObserver(onResize);
      resizeObserver.observe(host);
    } else {
      window.addEventListener('resize', onResize, { passive: true });
    }
    if (typeof IntersectionObserver === 'function') {
      screenObserver = new IntersectionObserver((entries) => {
        onScreen = entries.some((entry) => entry.isIntersecting);
        updateLoop();
      });
      screenObserver.observe(host);
    }
    document.addEventListener('visibilitychange', updateLoop);
    updateLoop();
  }
})();

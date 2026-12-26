import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

export type StationId = "documents" | "access" | "search" | "fusion" | "rerank" | "llm" | "answer";

export const STATIONS: StationId[] = [
  "documents",
  "access",
  "search",
  "fusion",
  "rerank",
  "llm",
  "answer",
];

// The path runs left to right along the back, then returns along the front.
const PLACES: Record<StationId, [number, number]> = {
  documents: [-10, -5],
  access: [-4, -5],
  search: [3, -5],
  fusion: [10, -2.5],
  rerank: [8.5, 4],
  llm: [0, 5],
  answer: [-9, 4.5],
};

export interface Colors {
  background: string;
  surface: string;
  ink: string;
  muted: string;
  accent: string;
  mark: string;
}

export interface SceneHandle {
  select: (id: StationId | null) => void;
  dispose: () => void;
}

interface Options {
  canvas: HTMLCanvasElement;
  labels: Map<StationId, HTMLElement>;
  colors: Colors;
  still: boolean;
  onSelect: (id: StationId) => void;
}

export function createScene({ canvas, labels, colors, still, onSelect }: Options): SceneHandle {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(colors.background);
  const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 200);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = !still;
  controls.enablePan = false;
  controls.maxPolarAngle = 1.45;
  controls.minDistance = 8;
  controls.maxDistance = 70;

  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a9490, 2.4));
  const sun = new THREE.DirectionalLight(0xffffff, 2);
  sun.position.set(6, 14, 10);
  scene.add(sun);

  const materials = {
    paper: new THREE.MeshStandardMaterial({ color: "#ffffff", roughness: 0.9 }),
    ink: new THREE.MeshStandardMaterial({ color: "#aab3b0" }),
    accent: new THREE.MeshStandardMaterial({ color: colors.accent, roughness: 0.55 }),
    muted: new THREE.MeshStandardMaterial({ color: colors.muted, roughness: 0.7 }),
    mark: new THREE.MeshStandardMaterial({ color: colors.mark, roughness: 0.5 }),
    glass: new THREE.MeshStandardMaterial({
      color: colors.accent,
      transparent: true,
      opacity: 0.16,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
    base: new THREE.MeshStandardMaterial({ color: colors.surface, roughness: 1 }),
    line: new THREE.LineBasicMaterial({ color: colors.muted, transparent: true, opacity: 0.35 }),
  };

  const box = (w: number, h: number, d: number, m: THREE.Material, x = 0, y = 0, z = 0) => {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m);
    mesh.position.set(x, y, z);
    return mesh;
  };
  const ball = (r: number, m: THREE.Material, x: number, y: number, z: number) => {
    const mesh = new THREE.Mesh(new THREE.SphereGeometry(r, 12, 8), m);
    mesh.position.set(x, y, z);
    return mesh;
  };

  /** A sheet standing upright, with a few lines of text. */
  const sheet = (marked: boolean) => {
    const g = new THREE.Group();
    g.add(box(1.7, 2.3, 0.06, materials.paper));
    for (let i = 0; i < 6; i++) {
      const highlight = marked && i === 2;
      g.add(
        box(
          i % 3 === 2 && !highlight ? 0.8 : 1.25,
          highlight ? 0.26 : 0.1,
          0.03,
          highlight ? materials.mark : materials.ink,
          i % 3 === 2 && !highlight ? -0.22 : 0,
          0.8 - i * 0.3,
          0.05,
        ),
      );
    }
    return g;
  };

  const spinners: THREE.Object3D[] = [];
  const pulses: { mesh: THREE.Object3D; layer: number }[] = [];

  const builders: Record<StationId, (g: THREE.Group) => void> = {
    documents: (g) => {
      for (let i = 0; i < 5; i++) {
        const page = sheet(false);
        page.position.set(i * 0.32 - 0.6, 1.5, i * 0.5 - 1);
        page.rotation.y = 0.25;
        g.add(page);
      }
    },
    access: (g) => {
      g.add(box(0.35, 3.6, 0.5, materials.accent, 0, 1.8, -1.5));
      g.add(box(0.35, 3.6, 0.5, materials.accent, 0, 1.8, 1.5));
      g.add(box(0.35, 0.4, 3.5, materials.accent, 0, 3.6, 0));
      const pane = new THREE.Mesh(new THREE.PlaneGeometry(2.6, 3.3), materials.glass);
      pane.rotation.y = Math.PI / 2;
      pane.position.y = 1.7;
      g.add(pane);
    },
    search: (g) => {
      // Keyword counts, meaning as points in space, and page-image patches.
      [0.8, 1.9, 1.2, 2.5].forEach((h, i) => {
        g.add(box(0.32, h, 0.32, materials.muted, -2.6 + i * 0.42, h / 2, 0));
      });
      const cloud = new THREE.Group();
      for (let i = 0; i < 46; i++) {
        const y = 1 - (2 * (i + 0.5)) / 46;
        const r = Math.sqrt(1 - y * y);
        const a = i * 2.39996;
        const near = i % 11 === 0;
        cloud.add(
          ball(
            near ? 0.13 : 0.07,
            near ? materials.mark : materials.accent,
            r * Math.cos(a) * 1.1,
            y * 1.1,
            r * Math.sin(a) * 1.1,
          ),
        );
      }
      cloud.position.set(0.35, 1.5, 0);
      spinners.push(cloud);
      g.add(cloud);
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 3; c++) {
          const hot = (r === 1 && c > 0) || (r === 2 && c === 1);
          g.add(
            box(
              0.46,
              0.46,
              0.12,
              hot ? materials.mark : materials.paper,
              2.1 + c * 0.52,
              0.6 + r * 0.52,
              0,
            ),
          );
        }
      }
    },
    fusion: (g) => {
      [-1, 0, 1].forEach((z, i) => {
        const arm = box(1.9, 0.22, 0.22, [materials.muted, materials.accent, materials.mark][i]!);
        arm.position.set(-0.85, 1.4, z * 0.75);
        arm.rotation.y = z * 0.65;
        g.add(arm);
      });
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.95, 0.2, 12, 40), materials.accent);
      ring.position.set(0.5, 1.4, 0);
      ring.rotation.y = Math.PI / 2;
      g.add(ring);
    },
    rerank: (g) => {
      [3, 2.3, 1.7, 1.1, 0.7].forEach((w, i) => {
        g.add(
          box(w, 0.36, 0.7, i === 0 ? materials.mark : materials.muted, (w - 3) / 2, 2.6 - i * 0.55),
        );
      });
    },
    llm: (g) => {
      const layers = 6;
      const side = 4;
      const at = (l: number, r: number, c: number) =>
        new THREE.Vector3(3.6 - l * 1.45, 0.55 + r * 0.8, (c - 1.5) * 0.8);
      const points: THREE.Vector3[] = [];
      for (let l = 0; l < layers; l++) {
        const slab = box(0.1, 3.4, 3.4, materials.glass, 3.6 - l * 1.45, 1.75, 0);
        g.add(slab);
        for (let r = 0; r < side; r++) {
          for (let c = 0; c < side; c++) {
            const p = at(l, r, c);
            const node = ball(0.14, materials.accent, p.x, p.y, p.z);
            pulses.push({ mesh: node, layer: l });
            g.add(node);
            if (l === layers - 1) continue;
            for (const [dr, dc] of [
              [0, 0],
              [1, 0],
              [0, 1],
              [-1, 1],
            ] as const) {
              const [r2, c2] = [(r + dr + side) % side, (c + dc) % side];
              points.push(p, at(l + 1, r2, c2));
            }
          }
        }
      }
      g.add(
        new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(points), materials.line),
      );
    },
    answer: (g) => {
      const page = sheet(true);
      page.scale.setScalar(1.35);
      page.position.y = 1.8;
      page.rotation.y = 0.2;
      g.add(page);
    },
  };

  const groups = new Map<StationId, THREE.Group>();
  for (const id of STATIONS) {
    const g = new THREE.Group();
    const [x, z] = PLACES[id];
    g.position.set(x, 0, z);
    builders[id](g);
    const wide = id === "llm" ? 5 : id === "search" ? 3.7 : 2.2;
    const pad = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 0.12, 64), materials.base.clone());
    pad.scale.set(wide, 1, id === "llm" ? 2.6 : 2.2);
    pad.position.y = -0.06;
    pad.name = "pad";
    g.add(pad);
    g.userData.id = id;
    groups.set(id, g);
    scene.add(g);
  }

  const curve = new THREE.CatmullRomCurve3(
    STATIONS.map((id) => new THREE.Vector3(PLACES[id][0], 0.12, PLACES[id][1])),
  );
  scene.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 160, 0.06, 8), materials.muted));
  const travellers = Array.from({ length: 9 }, () => {
    const dot = ball(0.16, materials.mark, 0, 0, 0);
    scene.add(dot);
    return dot;
  });

  let selected: StationId | null = null;
  const focus = new THREE.Vector3(0, 1, 0);
  let distance = 30;
  let moving = true;

  const wanted = () => {
    const tangent = Math.tan((camera.fov * Math.PI) / 360);
    const half = selected ? 6 : 14;
    distance = Math.max((selected ? 5.5 : 9) / tangent, half / (tangent * camera.aspect));
    if (selected) focus.set(PLACES[selected][0], 1.4, PLACES[selected][1]);
    else focus.set(0, 0.6, 0);
    moving = true;
  };

  const direction = new THREE.Vector3(0, 0.62, 1).normalize();
  const goal = new THREE.Vector3();
  const place = (amount: number) => {
    controls.target.lerp(focus, amount);
    goal.copy(direction).multiplyScalar(distance).add(focus);
    camera.position.lerp(goal, amount);
    if (camera.position.distanceTo(goal) < 0.05) moving = false;
  };
  controls.addEventListener("start", () => {
    moving = false; // the person has taken over the camera
  });

  const project = new THREE.Vector3();
  const draw = (time: number) => {
    if (moving) place(still ? 1 : 0.07);
    controls.update();
    for (const s of spinners) s.rotation.y = time * 0.25;
    const wave = (time * 3) % 9;
    for (const { mesh, layer } of pulses) {
      const lit = still ? 0 : Math.max(0, 1 - Math.abs(layer - wave));
      mesh.scale.setScalar(1 + lit * 0.9);
    }
    travellers.forEach((dot, i) => {
      dot.position.copy(curve.getPointAt((time * 0.035 + i / travellers.length) % 1));
    });
    renderer.render(scene, camera);
    const { clientWidth: w, clientHeight: h } = canvas;
    for (const [id, label] of labels) {
      const [x, z] = PLACES[id];
      project.set(x, id === "llm" || id === "access" ? 4.6 : 3.9, z).project(camera);
      label.style.transform = `translate(-50%, -100%) translate(${((project.x + 1) / 2) * w}px, ${((1 - project.y) / 2) * h}px)`;
    }
  };

  const resize = () => {
    const { clientWidth: w, clientHeight: h } = canvas;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    wanted();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  resize();
  place(1);

  const clock = new THREE.Clock();
  // The browser pauses this in a hidden tab.
  renderer.setAnimationLoop(() => draw(still ? 0 : clock.getElapsedTime()));

  const ray = new THREE.Raycaster();
  let down: [number, number] = [0, 0];
  const onDown = (e: PointerEvent) => {
    down = [e.clientX, e.clientY];
  };
  const onUp = (e: PointerEvent) => {
    if (Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return; // it was a drag
    const r = canvas.getBoundingClientRect();
    ray.setFromCamera(
      new THREE.Vector2(
        ((e.clientX - r.left) / r.width) * 2 - 1,
        1 - ((e.clientY - r.top) / r.height) * 2,
      ),
      camera,
    );
    let hit: THREE.Object3D | null = ray.intersectObjects([...groups.values()])[0]?.object ?? null;
    while (hit && !hit.userData.id) hit = hit.parent;
    if (hit) onSelect(hit.userData.id as StationId);
  };
  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointerup", onUp);

  return {
    select: (id) => {
      selected = id;
      for (const [key, g] of groups) {
        const pad = g.getObjectByName("pad") as THREE.Mesh<
          THREE.CylinderGeometry,
          THREE.MeshStandardMaterial
        >;
        pad.material.color.set(colors.surface);
        if (key === id) pad.material.color.lerp(new THREE.Color(colors.mark), 0.35);
      }
      wanted();
    },
    dispose: () => {
      renderer.setAnimationLoop(null);
      observer.disconnect();
      controls.dispose();
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointerup", onUp);
      scene.traverse((o) => {
        if (o instanceof THREE.Mesh || o instanceof THREE.LineSegments) {
          o.geometry.dispose();
          (o.material as THREE.Material).dispose();
        }
      });
      renderer.dispose();
    },
  };
}

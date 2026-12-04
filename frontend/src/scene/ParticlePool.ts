import * as THREE from 'three';

export interface BezierStreamSpec {
  key?: string;
  group?: string;
  p0: THREE.Vector3;
  p1: THREE.Vector3;
  p2: THREE.Vector3;
  colorA: THREE.Color;
  colorB: THREE.Color;
  count: number;
  speed: number;
  size: number;
  spread?: number;
  isBridge?: boolean;
}

const POOL_PARTICLE_VERT = /* glsl */ `
  attribute vec3 aColor;
  attribute float aSize;
  attribute float aAlpha;

  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    vColor = aColor;
    vAlpha = aAlpha;
    if (aAlpha <= 0.003) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      return;
    }
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = aSize * (205.0 / max(1.0, -mvPos.z));
    gl_Position = projectionMatrix * mvPos;
  }
`;

const POOL_PARTICLE_FRAG = /* glsl */ `
  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    if (vAlpha <= 0.003) discard;
    vec2 uv = gl_PointCoord - vec2(0.5);
    float d = length(uv) * 2.0;
    if (d > 1.0) discard;
    float core = exp(-d * d * 6.0);
    float halo = pow(max(0.0, 1.0 - d), 2.3) * 0.5;
    vec3 col = vColor + vec3(0.42) * core;
    gl_FragColor = vec4(col, (core + halo) * vAlpha);
  }
`;

interface ActiveRoute {
  key: string;
  group: string;
  spec: BezierStreamSpec;
  targetCount: number;
  liveCount: number;
  spawnAccum: number;
  morphSpawn: boolean;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(1e-5, edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function quantizeVec(v: THREE.Vector3): string {
  return `${Math.round(v.x * 2)},${Math.round(v.y * 2)},${Math.round(v.z * 2)}`;
}

/**
 * Persistent GPU-backed Bezier particle pool.
 * Eliminates harsh particle teleportation/resets when tokens shift, layers grow,
 * or attention/MoE routes update: existing particles morph smoothly along updated curves,
 * new routes emit organically from t=0, and removed routes glide and fade out cleanly.
 */
export class PersistentParticlePool {
  public readonly points: THREE.Points;
  private readonly capacity: number;

  // Dynamic GPU buffers
  private readonly posBuf: Float32Array;
  private readonly colBuf: Float32Array;
  private readonly sizeBuf: Float32Array;
  private readonly alphaBuf: Float32Array;
  private readonly posAttr: THREE.BufferAttribute;
  private readonly colAttr: THREE.BufferAttribute;
  private readonly sizeAttr: THREE.BufferAttribute;
  private readonly alphaAttr: THREE.BufferAttribute;

  // Per-slot CPU particle state (typed arrays -> zero GC churn per frame)
  private readonly state: Uint8Array; // 0 = free, 1 = active, 2 = retiring
  private readonly isBridge: Uint8Array;
  private readonly routeId: Int32Array;
  private readonly tArr: Float32Array;
  private readonly speedArr: Float32Array;
  private readonly tSpeedArr: Float32Array;
  private readonly sizeArr: Float32Array;
  private readonly tSizeArr: Float32Array;
  private readonly lifeAlpha: Float32Array;
  private readonly jitter: Float32Array; // xyz * capacity

  private readonly p0: Float32Array;
  private readonly p1: Float32Array;
  private readonly p2: Float32Array;
  private readonly tp0: Float32Array;
  private readonly tp1: Float32Array;
  private readonly tp2: Float32Array;

  private readonly colA: Float32Array;
  private readonly colB: Float32Array;
  private readonly tColA: Float32Array;
  private readonly tColB: Float32Array;

  private routes: ActiveRoute[] = [];
  private routeKeyToIdx = new Map<string, number>();
  private freeCursor = 0;

  constructor(capacity = 2400) {
    this.capacity = capacity;
    this.posBuf = new Float32Array(capacity * 3);
    this.colBuf = new Float32Array(capacity * 3);
    this.sizeBuf = new Float32Array(capacity);
    this.alphaBuf = new Float32Array(capacity);

    this.state = new Uint8Array(capacity);
    this.isBridge = new Uint8Array(capacity);
    this.routeId = new Int32Array(capacity).fill(-1);
    this.tArr = new Float32Array(capacity);
    this.speedArr = new Float32Array(capacity);
    this.tSpeedArr = new Float32Array(capacity);
    this.sizeArr = new Float32Array(capacity);
    this.tSizeArr = new Float32Array(capacity);
    this.lifeAlpha = new Float32Array(capacity);
    this.jitter = new Float32Array(capacity * 3);

    this.p0 = new Float32Array(capacity * 3);
    this.p1 = new Float32Array(capacity * 3);
    this.p2 = new Float32Array(capacity * 3);
    this.tp0 = new Float32Array(capacity * 3);
    this.tp1 = new Float32Array(capacity * 3);
    this.tp2 = new Float32Array(capacity * 3);

    this.colA = new Float32Array(capacity * 3);
    this.colB = new Float32Array(capacity * 3);
    this.tColA = new Float32Array(capacity * 3);
    this.tColB = new Float32Array(capacity * 3);

    const geo = new THREE.BufferGeometry();
    this.posAttr = new THREE.BufferAttribute(this.posBuf, 3);
    this.colAttr = new THREE.BufferAttribute(this.colBuf, 3);
    this.sizeAttr = new THREE.BufferAttribute(this.sizeBuf, 1);
    this.alphaAttr = new THREE.BufferAttribute(this.alphaBuf, 1);
    this.posAttr.setUsage(THREE.DynamicDrawUsage);
    this.colAttr.setUsage(THREE.DynamicDrawUsage);
    this.sizeAttr.setUsage(THREE.DynamicDrawUsage);
    this.alphaAttr.setUsage(THREE.DynamicDrawUsage);

    geo.setAttribute('position', this.posAttr);
    geo.setAttribute('aColor', this.colAttr);
    geo.setAttribute('aSize', this.sizeAttr);
    geo.setAttribute('aAlpha', this.alphaAttr);
    geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 8, 0), 55);

    const mat = new THREE.ShaderMaterial({
      vertexShader: POOL_PARTICLE_VERT,
      fragmentShader: POOL_PARTICLE_FRAG,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    this.points = new THREE.Points(geo, mat);
    this.points.frustumCulled = false;
  }

  public retireAll(): void {
    this.routes = [];
    this.routeKeyToIdx.clear();
    for (let i = 0; i < this.capacity; i++) {
      if (this.state[i] === 1) {
        this.state[i] = 2;
        this.routeId[i] = -1;
      }
    }
  }

  /**
   * Smoothly reconciles active Bezier particle streams without snapping or resetting.
   * - Exact key matches preserve particle progress `t` and smoothly morph their Bezier curves.
   * - Unmatched particles from the same logical `group` (e.g. same attention head or MoE layer)
   *   are smoothly rebound in-flight to new routes in that group so streams bend organically
   *   instead of emptying and redrawing from scratch during token stepping!
   */
  public setStreams(specs: BezierStreamSpec[], mode: 'grow' | 'morph' = 'morph'): void {
    const rawTotal = specs.reduce((s, x) => s + Math.max(0, x.count), 0);
    const scaleFactor = rawTotal > this.capacity * 0.85 ? (this.capacity * 0.85) / rawTotal : 1.0;

    const nextRoutes: ActiveRoute[] = [];
    const nextMap = new Map<string, number>();

    for (let sIdx = 0; sIdx < specs.length; sIdx++) {
      const sp = specs[sIdx];
      if (sp.count <= 0) continue;
      const count = Math.max(1, Math.round(sp.count * scaleFactor));
      const baseKey = sp.key || `${sp.isBridge ? 'B:' : 'R:'}${quantizeVec(sp.p0)}->${quantizeVec(sp.p2)}`;
      let key = baseKey;
      let dup = 1;
      while (nextMap.has(key)) {
        key = `${baseKey}#${dup++}`;
      }
      const rIdx = nextRoutes.length;
      nextMap.set(key, rIdx);
      nextRoutes.push({
        key,
        group: sp.group || (sp.isBridge ? 'bridge' : 'default'),
        spec: sp,
        targetCount: count,
        liveCount: 0,
        spawnAccum: 0,
        morphSpawn: mode === 'morph',
      });
    }

    // Pass 1: Keep exact key matches in-place; collect displaced active particles by group for in-flight rebinding
    const oldRoutes = this.routes;
    const orphansByGroup = new Map<string, number[]>();

    for (let i = 0; i < this.capacity; i++) {
      if (this.state[i] !== 1) continue;
      const oldIdx = this.routeId[i];
      const oldRoute = oldIdx >= 0 && oldIdx < oldRoutes.length ? oldRoutes[oldIdx] : null;
      const oldKey = oldRoute ? oldRoute.key : '';
      const mappedIdx = oldKey ? nextMap.get(oldKey) : undefined;

      if (mappedIdx !== undefined) {
        const nr = nextRoutes[mappedIdx];
        if (nr.liveCount < nr.targetCount) {
          nr.liveCount++;
          this.routeId[i] = mappedIdx;
          this.assignRouteTargetToSlot(i, nr.spec, false);
          continue;
        }
      }

      // Hold as rebind candidate inside its logical group before retiring
      const grp = oldRoute?.group || 'default';
      let bucket = orphansByGroup.get(grp);
      if (!bucket) {
        bucket = [];
        orphansByGroup.set(grp, bucket);
      }
      bucket.push(i);
    }

    // Pass 2: Smoothly rebind orphan particles to underfilled routes in the SAME logical group!
    // Particles bend smoothly in mid-air toward the new target without resetting `t` or fading out.
    for (let r = 0; r < nextRoutes.length; r++) {
      const nr = nextRoutes[r];
      if (nr.liveCount >= nr.targetCount) continue;
      const bucket = orphansByGroup.get(nr.group);
      if (!bucket || bucket.length === 0) continue;
      while (nr.liveCount < nr.targetCount && bucket.length > 0) {
        const slot = bucket.pop()!;
        nr.liveCount++;
        this.routeId[slot] = r;
        this.assignRouteTargetToSlot(slot, nr.spec, false);
      }
    }

    // Any remaining orphans gently glide to completion and fade out
    orphansByGroup.forEach((bucket) => {
      for (const slot of bucket) {
        this.state[slot] = 2;
        this.routeId[slot] = -1;
      }
    });

    // Pass 3: Seed genuinely brand-new routes
    // - In 'grow' mode (initial tower build / typing): emit organically from source t=0
    // - In 'morph' mode (stepping between tokens): distribute evenly along curve with gentle fade-in (zero restart feel!)
    for (let r = 0; r < nextRoutes.length; r++) {
      const nr = nextRoutes[r];
      const deficit = nr.targetCount - nr.liveCount;
      if (deficit <= 0) continue;
      if (mode === 'morph') {
        for (let k = 0; k < deficit; k++) {
          const slot = this.allocSlot();
          if (slot < 0) break;
          const distributedT = (k + Math.random() * 0.7) / Math.max(1, deficit);
          this.initSlot(slot, r, nr.spec, distributedT % 1.0);
          nr.liveCount++;
        }
      } else if (nr.liveCount === 0) {
        const initBatch = Math.min(nr.targetCount, Math.max(1, Math.ceil(nr.targetCount * 0.22)));
        for (let k = 0; k < initBatch; k++) {
          const slot = this.allocSlot();
          if (slot < 0) break;
          this.initSlot(slot, r, nr.spec, (k / Math.max(1, initBatch)) * 0.14);
          nr.liveCount++;
        }
      }
    }

    this.routes = nextRoutes;
    this.routeKeyToIdx = nextMap;
  }

  private allocSlot(): number {
    for (let step = 0; step < this.capacity; step++) {
      const idx = (this.freeCursor + step) % this.capacity;
      if (this.state[idx] === 0) {
        this.freeCursor = (idx + 1) % this.capacity;
        return idx;
      }
    }
    // Fallback: reclaim the faintest retiring particle
    let best = -1;
    let lowest = 1e9;
    for (let i = 0; i < this.capacity; i++) {
      if (this.state[i] === 2 && this.lifeAlpha[i] < lowest) {
        lowest = this.lifeAlpha[i];
        best = i;
      }
    }
    return best;
  }

  private assignRouteTargetToSlot(slot: number, spec: BezierStreamSpec, snapNow: boolean): void {
    const i3 = slot * 3;
    this.tp0[i3] = spec.p0.x;
    this.tp0[i3 + 1] = spec.p0.y;
    this.tp0[i3 + 2] = spec.p0.z;
    this.tp1[i3] = spec.p1.x;
    this.tp1[i3 + 1] = spec.p1.y;
    this.tp1[i3 + 2] = spec.p1.z;
    this.tp2[i3] = spec.p2.x;
    this.tp2[i3 + 1] = spec.p2.y;
    this.tp2[i3 + 2] = spec.p2.z;

    this.tColA[i3] = spec.colorA.r;
    this.tColA[i3 + 1] = spec.colorA.g;
    this.tColA[i3 + 2] = spec.colorA.b;
    this.tColB[i3] = spec.colorB.r;
    this.tColB[i3 + 1] = spec.colorB.g;
    this.tColB[i3 + 2] = spec.colorB.b;

    this.tSpeedArr[slot] = spec.speed * (0.9 + ((slot * 2654435761) % 100) * 0.002);
    this.tSizeArr[slot] = spec.size * (0.82 + ((slot * 1597334677) % 100) * 0.004);
    this.isBridge[slot] = spec.isBridge ? 1 : 0;

    if (snapNow) {
      this.p0[i3] = this.tp0[i3];
      this.p0[i3 + 1] = this.tp0[i3 + 1];
      this.p0[i3 + 2] = this.tp0[i3 + 2];
      this.p1[i3] = this.tp1[i3];
      this.p1[i3 + 1] = this.tp1[i3 + 1];
      this.p1[i3 + 2] = this.tp1[i3 + 2];
      this.p2[i3] = this.tp2[i3];
      this.p2[i3 + 1] = this.tp2[i3 + 1];
      this.p2[i3 + 2] = this.tp2[i3 + 2];

      this.colA[i3] = this.tColA[i3];
      this.colA[i3 + 1] = this.tColA[i3 + 1];
      this.colA[i3 + 2] = this.tColA[i3 + 2];
      this.colB[i3] = this.tColB[i3];
      this.colB[i3 + 1] = this.tColB[i3 + 1];
      this.colB[i3 + 2] = this.tColB[i3 + 2];

      this.speedArr[slot] = this.tSpeedArr[slot];
      this.sizeArr[slot] = this.tSizeArr[slot];
    }
  }

  private initSlot(slot: number, rIdx: number, spec: BezierStreamSpec, initialT: number): void {
    const i3 = slot * 3;
    const spread = spec.spread ?? 0.05;
    this.state[slot] = 1;
    this.routeId[slot] = rIdx;
    this.tArr[slot] = initialT;
    this.lifeAlpha[slot] = 0.02;
    this.jitter[i3] = (Math.random() - 0.5) * spread;
    this.jitter[i3 + 1] = (Math.random() - 0.5) * spread;
    this.jitter[i3 + 2] = (Math.random() - 0.5) * spread;
    this.assignRouteTargetToSlot(slot, spec, true);
  }

  public update(
    rawDt: number,
    slowFactor: number,
    collapseT: number,
    collapseCenterY: number,
    globalFade = 1.0,
  ): void {
    const dt = Math.min(0.05, Math.max(0.0001, rawDt));
    const curveLerp = 1 - Math.exp(-7.5 * dt);

    // 1. Staggered organic spawning for routes still filling up from p0 (t=0)
    for (let r = 0; r < this.routes.length; r++) {
      const nr = this.routes[r];
      if (nr.liveCount >= nr.targetCount) continue;
      const emitRate = Math.max(8, nr.targetCount * Math.max(0.75, nr.spec.speed) * 1.45);
      nr.spawnAccum += dt * emitRate * Math.max(0.35, slowFactor);
      let toSpawn = Math.floor(nr.spawnAccum);
      if (toSpawn > 0) {
        nr.spawnAccum -= toSpawn;
        toSpawn = Math.min(toSpawn, nr.targetCount - nr.liveCount);
        for (let k = 0; k < toSpawn; k++) {
          const slot = this.allocSlot();
          if (slot < 0) break;
          this.initSlot(slot, r, nr.spec, (k / Math.max(1, toSpawn)) * 0.03);
          nr.liveCount++;
        }
      }
    }

    const towerParticleFade = 1 - smoothstep(0.0, 0.58, collapseT);
    const bridgeParticleFade = smoothstep(0.28, 0.85, collapseT);

    // 2. Integrate particle flight, morph curves, evaluate Bezier, write GPU attributes
    for (let i = 0; i < this.capacity; i++) {
      const st = this.state[i];
      if (st === 0) {
        this.alphaBuf[i] = 0;
        continue;
      }

      const i3 = i * 3;
      // Smoothly morph curve endpoints & colors (no jumps when layout shifts!)
      this.p0[i3] += (this.tp0[i3] - this.p0[i3]) * curveLerp;
      this.p0[i3 + 1] += (this.tp0[i3 + 1] - this.p0[i3 + 1]) * curveLerp;
      this.p0[i3 + 2] += (this.tp0[i3 + 2] - this.p0[i3 + 2]) * curveLerp;

      this.p1[i3] += (this.tp1[i3] - this.p1[i3]) * curveLerp;
      this.p1[i3 + 1] += (this.tp1[i3 + 1] - this.p1[i3 + 1]) * curveLerp;
      this.p1[i3 + 2] += (this.tp1[i3 + 2] - this.p1[i3 + 2]) * curveLerp;

      this.p2[i3] += (this.tp2[i3] - this.p2[i3]) * curveLerp;
      this.p2[i3 + 1] += (this.tp2[i3 + 1] - this.p2[i3 + 1]) * curveLerp;
      this.p2[i3 + 2] += (this.tp2[i3 + 2] - this.p2[i3 + 2]) * curveLerp;

      this.colA[i3] += (this.tColA[i3] - this.colA[i3]) * curveLerp;
      this.colA[i3 + 1] += (this.tColA[i3 + 1] - this.colA[i3 + 1]) * curveLerp;
      this.colA[i3 + 2] += (this.tColA[i3 + 2] - this.colA[i3 + 2]) * curveLerp;

      this.colB[i3] += (this.tColB[i3] - this.colB[i3]) * curveLerp;
      this.colB[i3 + 1] += (this.tColB[i3 + 1] - this.colB[i3 + 1]) * curveLerp;
      this.colB[i3 + 2] += (this.tColB[i3 + 2] - this.colB[i3 + 2]) * curveLerp;

      this.speedArr[i] += (this.tSpeedArr[i] - this.speedArr[i]) * curveLerp;
      this.sizeArr[i] += (this.tSizeArr[i] - this.sizeArr[i]) * curveLerp;

      let t = this.tArr[i] + this.speedArr[i] * slowFactor * dt;

      if (st === 1) {
        this.lifeAlpha[i] = Math.min(1.0, this.lifeAlpha[i] + dt * 3.2);
        if (t >= 1.0) {
          t -= Math.floor(t);
          // Re-snap curve slightly on clean wrap at origin so loops stay crisp
          this.p0[i3] = this.tp0[i3];
          this.p0[i3 + 1] = this.tp0[i3 + 1];
          this.p0[i3 + 2] = this.tp0[i3 + 2];
        }
      } else {
        // Retiring: keep gliding toward destination and fade smoothly
        this.lifeAlpha[i] -= dt * 2.5;
        if (this.lifeAlpha[i] <= 0.005 || t >= 1.0) {
          this.state[i] = 0;
          this.routeId[i] = -1;
          this.alphaBuf[i] = 0;
          continue;
        }
      }

      this.tArr[i] = t;
      const inv = 1 - t;
      const w0 = inv * inv;
      const w1 = 2 * inv * t;
      const w2 = t * t;
      const env = Math.sin(t * Math.PI);

      let px = w0 * this.p0[i3] + w1 * this.p1[i3] + w2 * this.p2[i3] + this.jitter[i3] * env;
      let py = w0 * this.p0[i3 + 1] + w1 * this.p1[i3 + 1] + w2 * this.p2[i3 + 1] + this.jitter[i3 + 1] * env;
      let pz = w0 * this.p0[i3 + 2] + w1 * this.p1[i3 + 2] + w2 * this.p2[i3 + 2] + this.jitter[i3 + 2] * env;

      const bridge = this.isBridge[i] === 1;
      let modeFade = bridge ? bridgeParticleFade : towerParticleFade;
      if (!bridge && collapseT > 0.001) {
        py = py + (collapseCenterY - py) * (collapseT * 0.72);
        px *= 1 - collapseT * 0.35;
      }

      const flightEnv = smoothstep(0.0, 0.08, t) * smoothstep(1.0, 0.94, t);
      const alpha = flightEnv * this.lifeAlpha[i] * modeFade * globalFade;

      this.posBuf[i3] = px;
      this.posBuf[i3 + 1] = py;
      this.posBuf[i3 + 2] = pz;

      this.colBuf[i3] = this.colA[i3] + (this.colB[i3] - this.colA[i3]) * t;
      this.colBuf[i3 + 1] = this.colA[i3 + 1] + (this.colB[i3 + 1] - this.colA[i3 + 1]) * t;
      this.colBuf[i3 + 2] = this.colA[i3 + 2] + (this.colB[i3 + 2] - this.colA[i3 + 2]) * t;

      this.sizeBuf[i] = this.sizeArr[i] * (0.85 + 0.15 * this.lifeAlpha[i]);
      this.alphaBuf[i] = alpha;
    }

    this.posAttr.needsUpdate = true;
    this.colAttr.needsUpdate = true;
    this.sizeAttr.needsUpdate = true;
    this.alphaAttr.needsUpdate = true;
  }

  public dispose(): void {
    this.points.geometry.dispose();
    (this.points.material as THREE.Material).dispose();
  }
}

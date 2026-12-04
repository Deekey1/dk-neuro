import * as THREE from 'three';

export interface FlowLineSpec {
  key: string;
  p0: THREE.Vector3;
  p1: THREE.Vector3;
  p2: THREE.Vector3;
  colorA: THREE.Color;
  colorB: THREE.Color;
  speed?: number;
  density?: number;
  baseAlpha?: number;
  pulseAlpha?: number;
}

const MORPH_LINE_VERT = /* glsl */ `
  attribute float aProgress;
  varying float vProgress;
  void main() {
    vProgress = aProgress;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const MORPH_LINE_FRAG = /* glsl */ `
  uniform float uTime;
  uniform float uSpeed;
  uniform float uDensity;
  uniform float uBaseAlpha;
  uniform float uPulseAlpha;
  uniform float uFade;
  uniform vec3 uColorA;
  uniform vec3 uColorB;
  varying float vProgress;

  void main() {
    if (uFade <= 0.003) discard;
    vec3 baseCol = mix(uColorA, uColorB, vProgress);
    float phase1 = fract(vProgress * uDensity - uTime * uSpeed);
    float streak1 = smoothstep(0.66, 0.97, phase1) * smoothstep(1.0, 0.96, phase1);
    float phase2 = fract(vProgress * (uDensity * 2.0) - uTime * (uSpeed * 1.35) + 0.42);
    float streak2 = pow(max(0.0, sin(phase2 * 3.14159)), 10.0) * 0.5;

    float alpha = (uBaseAlpha + uPulseAlpha * (streak1 + streak2)) * uFade;
    vec3 finalCol = baseCol + vec3(0.32, 0.35, 0.4) * streak1 * uPulseAlpha;
    gl_FragColor = vec4(finalCol, clamp(alpha, 0.0, 1.0));
  }
`;

interface ManagedFlowLine {
  key: string;
  line: THREE.Line;
  posAttr: THREE.BufferAttribute;
  mat: THREE.ShaderMaterial;

  p0: THREE.Vector3;
  p1: THREE.Vector3;
  p2: THREE.Vector3;
  tp0: THREE.Vector3;
  tp1: THREE.Vector3;
  tp2: THREE.Vector3;

  colA: THREE.Color;
  colB: THREE.Color;
  tColA: THREE.Color;
  tColB: THREE.Color;

  curBaseAlpha: number;
  targetBaseAlpha: number;
  curPulseAlpha: number;
  targetPulseAlpha: number;
  curSpeed: number;
  targetSpeed: number;
  curDensity: number;
  targetDensity: number;

  curFade: number;
  targetFade: number;
  retiring: boolean;
}

const SEGMENTS = 22;

/**
 * Persistent morphing quadratic-Bezier flow lines.
 * Eliminates harsh clearing/redrawing flashes when stepping through tokens:
 * existing lines smoothly bend their endpoints, blend colors/intensity in place,
 * newly added lines fade in gently, and removed lines fade out smoothly.
 */
export class PersistentFlowLines {
  public readonly group: THREE.Group;
  private readonly lines = new Map<string, ManagedFlowLine>();

  constructor(targetGroup: THREE.Group) {
    this.group = targetGroup;
  }

  public retireAll(): void {
    this.lines.forEach((item) => {
      item.retiring = true;
      item.targetFade = 0;
    });
  }

  public syncLines(specs: FlowLineSpec[], timeNow: number): void {
    const seen = new Set<string>();

    for (const sp of specs) {
      seen.add(sp.key);
      let item = this.lines.get(sp.key);
      if (!item) {
        item = this.createLine(sp, timeNow);
        this.lines.set(sp.key, item);
      }

      item.retiring = false;
      item.targetFade = 1.0;
      item.tp0.copy(sp.p0);
      item.tp1.copy(sp.p1);
      item.tp2.copy(sp.p2);
      item.tColA.copy(sp.colorA);
      item.tColB.copy(sp.colorB);
      item.targetBaseAlpha = sp.baseAlpha ?? 0.22;
      item.targetPulseAlpha = sp.pulseAlpha ?? 0.72;
      item.targetSpeed = sp.speed ?? 0.95;
      item.targetDensity = sp.density ?? 2.0;
    }

    this.lines.forEach((item, key) => {
      if (!seen.has(key) && !item.retiring) {
        item.retiring = true;
        item.targetFade = 0;
      }
    });
  }

  private createLine(sp: FlowLineSpec, timeNow: number): ManagedFlowLine {
    const count = SEGMENTS + 1;
    const posBuf = new Float32Array(count * 3);
    const progBuf = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const t = i / SEGMENTS;
      progBuf[i] = t;
      const inv = 1 - t;
      const w0 = inv * inv;
      const w1 = 2 * inv * t;
      const w2 = t * t;
      posBuf[i * 3] = w0 * sp.p0.x + w1 * sp.p1.x + w2 * sp.p2.x;
      posBuf[i * 3 + 1] = w0 * sp.p0.y + w1 * sp.p1.y + w2 * sp.p2.y;
      posBuf[i * 3 + 2] = w0 * sp.p0.z + w1 * sp.p1.z + w2 * sp.p2.z;
    }

    const geo = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(posBuf, 3);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('position', posAttr);
    geo.setAttribute('aProgress', new THREE.BufferAttribute(progBuf, 1));

    const mat = new THREE.ShaderMaterial({
      vertexShader: MORPH_LINE_VERT,
      fragmentShader: MORPH_LINE_FRAG,
      uniforms: {
        uTime: { value: timeNow },
        uSpeed: { value: sp.speed ?? 0.95 },
        uDensity: { value: sp.density ?? 2.0 },
        uBaseAlpha: { value: sp.baseAlpha ?? 0.22 },
        uPulseAlpha: { value: sp.pulseAlpha ?? 0.72 },
        uFade: { value: 0.0 },
        uColorA: { value: sp.colorA.clone() },
        uColorB: { value: sp.colorB.clone() },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    const line = new THREE.Line(geo, mat);
    line.frustumCulled = false;
    this.group.add(line);

    return {
      key: sp.key,
      line,
      posAttr,
      mat,
      p0: sp.p0.clone(),
      p1: sp.p1.clone(),
      p2: sp.p2.clone(),
      tp0: sp.p0.clone(),
      tp1: sp.p1.clone(),
      tp2: sp.p2.clone(),
      colA: sp.colorA.clone(),
      colB: sp.colorB.clone(),
      tColA: sp.colorA.clone(),
      tColB: sp.colorB.clone(),
      curBaseAlpha: sp.baseAlpha ?? 0.22,
      targetBaseAlpha: sp.baseAlpha ?? 0.22,
      curPulseAlpha: sp.pulseAlpha ?? 0.72,
      targetPulseAlpha: sp.pulseAlpha ?? 0.72,
      curSpeed: sp.speed ?? 0.95,
      targetSpeed: sp.speed ?? 0.95,
      curDensity: sp.density ?? 2.0,
      targetDensity: sp.density ?? 2.0,
      curFade: 0.0,
      targetFade: 1.0,
      retiring: false,
    };
  }

  public update(rawDt: number, timeNow: number, groupFade = 1.0): void {
    const dt = Math.min(0.05, Math.max(0.0001, rawDt));
    const kGeom = 1 - Math.exp(-10.5 * dt);
    const kFade = 1 - Math.exp(-7.5 * dt);
    const toRemove: string[] = [];

    this.lines.forEach((item, key) => {
      item.p0.lerp(item.tp0, kGeom);
      item.p1.lerp(item.tp1, kGeom);
      item.p2.lerp(item.tp2, kGeom);
      item.colA.lerp(item.tColA, kGeom);
      item.colB.lerp(item.tColB, kGeom);

      item.curBaseAlpha += (item.targetBaseAlpha - item.curBaseAlpha) * kGeom;
      item.curPulseAlpha += (item.targetPulseAlpha - item.curPulseAlpha) * kGeom;
      item.curSpeed += (item.targetSpeed - item.curSpeed) * kGeom;
      item.curDensity += (item.targetDensity - item.curDensity) * kGeom;
      item.curFade += (item.targetFade - item.curFade) * kFade;

      const arr = item.posAttr.array as Float32Array;
      for (let i = 0; i <= SEGMENTS; i++) {
        const t = i / SEGMENTS;
        const inv = 1 - t;
        const w0 = inv * inv;
        const w1 = 2 * inv * t;
        const w2 = t * t;
        const i3 = i * 3;
        arr[i3] = w0 * item.p0.x + w1 * item.p1.x + w2 * item.p2.x;
        arr[i3 + 1] = w0 * item.p0.y + w1 * item.p1.y + w2 * item.p2.y;
        arr[i3 + 2] = w0 * item.p0.z + w1 * item.p1.z + w2 * item.p2.z;
      }
      item.posAttr.needsUpdate = true;

      const u = item.mat.uniforms;
      u.uTime.value = timeNow;
      u.uColorA.value.copy(item.colA);
      u.uColorB.value.copy(item.colB);
      u.uBaseAlpha.value = item.curBaseAlpha;
      u.uPulseAlpha.value = item.curPulseAlpha;
      u.uSpeed.value = item.curSpeed;
      u.uDensity.value = item.curDensity;
      u.uFade.value = item.curFade * groupFade;

      if (item.retiring && item.curFade < 0.015) {
        toRemove.push(key);
      }
    });

    for (const key of toRemove) {
      const item = this.lines.get(key);
      if (item) {
        this.group.remove(item.line);
        item.line.geometry.dispose();
        item.mat.dispose();
        this.lines.delete(key);
      }
    }
  }
}

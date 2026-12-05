import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  CSS2DRenderer as LabelRenderer,
  CSS2DObject as LabelObject,
} from 'three/examples/jsm/renderers/CSS2DRenderer.js';
import {
  CSS3DRenderer,
  CSS3DObject,
} from 'three/examples/jsm/renderers/CSS3DRenderer.js';
import type {
  AgentSceneState,
  FaultMode,
  InspectedElement,
  LoopCoreTrace,
  RagTrace,
  SamplingInfo,
  SceneVisibilityConfig,
  StepMemoryInfo,
  TokenizationTrace,
  TokenMeta,
  TokenStepTrace,
  TrainStepRecord,
  VisionInitInfo,
} from '../types';
import { PersistentParticlePool, type BezierStreamSpec } from './ParticlePool';
import { PersistentFlowLines, type FlowLineSpec } from './PersistentFlowLines';
import { PersistentTokenRunway, type TokenVisualTarget } from './TokenRunway';
import { VisionStage3D } from './VisionStage3D';
import { AgentOrbit3D } from './AgentOrbit3D';

export type ScenePhase = 'idle' | 'tokenizing' | 'prefill' | 'active';

interface ClickableMeta {
  element: InspectedElement;
  focusPos: THREE.Vector3;
  boxSize?: THREE.Vector3;
  boxEuler?: THREE.Euler;
}

interface LayerNodeTargets {
  shelfBoost: number;
  resIntensity: number;
  resColor: THREE.Color;
  routerIntensity: number;
  routerColor: THREE.Color;
  headIntensities: number[];
  headColors: THREE.Color[];
  expertIntensities: number[];
  expertScales: number[];
  expertColors: THREE.Color[];
}

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function smoothstep01(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / Math.max(1e-5, edge1 - edge0));
  return t * t * (3 - 2 * t);
}

function easeOutCubic(t: number): number {
  const inv = 1 - clamp01(t);
  return 1 - inv * inv * inv;
}

function easeInOutCubic(t: number): number {
  const c = clamp01(t);
  return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
}

function isObjectChainVisible(obj: THREE.Object3D): boolean {
  let cur: THREE.Object3D | null = obj;
  while (cur) {
    if (!cur.visible) return false;
    cur = cur.parent;
  }
  return true;
}

const THERMAL_STOPS = [
  new THREE.Color(0x2563eb), // 0.00 Deep Cryo Blue (Input)
  new THREE.Color(0x06b6d4), // 0.22 Cold Cyan
  new THREE.Color(0x10b981), // 0.44 Cool-Warm Emerald
  new THREE.Color(0xeab308), // 0.66 Warm Gold
  new THREE.Color(0xf97316), // 0.84 Hot Solar Orange
  new THREE.Color(0xf43f5e), // 1.00 Incandescent Crimson-Rose (Output Peak)
];

export function getThermalColor(t: number): THREE.Color {
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (THERMAL_STOPS.length - 1);
  const idx = Math.min(Math.floor(scaled), THERMAL_STOPS.length - 2);
  const frac = scaled - idx;
  return THERMAL_STOPS[idx].clone().lerp(THERMAL_STOPS[idx + 1], frac);
}

export function getThermalHex(t: number): string {
  return `#${getThermalColor(t).getHexString()}`;
}

function formatProb(p: number): string {
  const pct = p * 100;
  if (pct >= 99.95) return '100%';
  if (pct >= 10) return `${pct.toFixed(0)}%`;
  if (pct >= 0.1) return `${pct.toFixed(1)}%`;
  return '<0.1%';
}

function formatTokenGlyph(disp: string): string {
  if (!disp || disp === ' ' || disp === '␣') return '␣';
  return disp;
}

// --- Custom GLSL Shaders ---

// 1. Frosted Matte Glass Shelf Shader with Subtle Specular Reflex & Node Under-Glow
const FROSTED_SHELF_VERT = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vWorldPos;
  void main() {
    vUv = uv;
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const FROSTED_SHELF_FRAG = /* glsl */ `
  uniform vec3 uTint;
  uniform float uActiveBoost;
  uniform float uTime;
  uniform float uFade;
  varying vec2 vUv;
  varying vec3 vWorldPos;

  float sdRoundBox(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + r;
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
  }

  float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }

  void main() {
    if (uFade <= 0.003) discard;
    // Aspect-corrected rounded box SDF (shelf is 15.4 x 5.2)
    vec2 aspect = vec2(1.48, 0.5);
    vec2 p = (vUv - 0.5) * 2.0 * aspect;
    float d = sdRoundBox(p, aspect - vec2(0.02), 0.085);
    if (d > 0.006) discard;

    float edgeMask = 1.0 - smoothstep(-0.008, 0.005, d);
    float rim = smoothstep(-0.032, -0.004, d) * edgeMask;

    // View-dependent frosted glass specular reflex
    vec3 viewDir = normalize(cameraPosition - vWorldPos);
    vec3 normal = vec3(0.0, 1.0, 0.0);
    float fresnel = pow(1.0 - clamp(dot(normal, viewDir), 0.0, 1.0), 2.6);

    // Subtle moving diagonal sheen + view specular
    vec3 lightDir = normalize(vec3(0.35 + sin(uTime * 0.22) * 0.12, 0.88, 0.48));
    vec3 halfV = normalize(lightDir + viewDir);
    float spec = pow(max(0.0, dot(normal, halfV)), 22.0);

    // Soft local light reflexes directly underneath Attention (-4.4), Residual (0), and MoE (+4.2)
    float glowAttn = exp(-length(vWorldPos.xz - vec2(-4.35, 0.0)) * 0.85) * 0.14;
    float glowRes  = exp(-length(vWorldPos.xz - vec2(0.0, 0.0)) * 1.15) * 0.18;
    float glowMoe  = exp(-length(vWorldPos.xz - vec2(4.1, 0.0)) * 0.72) * 0.15;
    float localReflex = (glowAttn + glowRes + glowMoe) * (0.5 + 0.5 * uActiveBoost);

    // Micro-etched frosted grain
    float grain = (hash21(vUv * 460.0) - 0.5) * 0.022;

    vec3 glassBase = mix(vec3(0.055, 0.082, 0.14), uTint * 0.34, 0.28 + 0.18 * uActiveBoost);
    vec3 reflexCol = mix(vec3(0.72, 0.84, 1.0), uTint + vec3(0.28), 0.45);

    vec3 col = glassBase
             + reflexCol * (spec * 0.22 + fresnel * 0.16)
             + uTint * localReflex
             + reflexCol * rim * (0.28 + 0.22 * uActiveBoost)
             + grain;

    float alpha = (0.14 + fresnel * 0.11 + spec * 0.09 + localReflex * 0.35 + rim * 0.36) * edgeMask * uFade;
    gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.68));
  }
`;

// 2. Thin Directional Flow Line Shader with Smooth Progressive Growth (uDrawProgress) & Fade
const FLOW_LINE_VERT = /* glsl */ `
  attribute float aProgress;
  varying float vProgress;
  void main() {
    vProgress = aProgress;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const FLOW_LINE_FRAG = /* glsl */ `
  uniform float uTime;
  uniform float uSpeed;
  uniform float uDensity;
  uniform float uBaseAlpha;
  uniform float uPulseAlpha;
  uniform float uDrawProgress;
  uniform float uFade;
  uniform vec3 uColorA;
  uniform vec3 uColorB;
  varying float vProgress;

  void main() {
    if (uFade <= 0.003 || vProgress > uDrawProgress) discard;
    vec3 baseCol = mix(uColorA, uColorB, vProgress);
    float phase1 = fract(vProgress * uDensity - uTime * uSpeed);
    float streak1 = smoothstep(0.66, 0.97, phase1) * smoothstep(1.0, 0.96, phase1);
    float phase2 = fract(vProgress * (uDensity * 2.0) - uTime * (uSpeed * 1.35) + 0.42);
    float streak2 = pow(max(0.0, sin(phase2 * 3.14159)), 10.0) * 0.5;

    float headBand = smoothstep(max(0.0, uDrawProgress - 0.14), uDrawProgress, vProgress);
    float headActive = smoothstep(0.01, 0.08, uDrawProgress) * (1.0 - smoothstep(0.95, 1.0, uDrawProgress));
    float headGlow = headBand * headActive * 0.72;

    float alpha = (uBaseAlpha + uPulseAlpha * (streak1 + streak2) + headGlow) * uFade;
    vec3 finalCol = baseCol + vec3(0.32, 0.35, 0.4) * (streak1 * uPulseAlpha + headGlow);
    gl_FragColor = vec4(finalCol, clamp(alpha, 0.0, 1.0));
  }
`;

const STREAM_PARTICLE_FRAG = /* glsl */ `
  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    vec2 uv = gl_PointCoord - vec2(0.5);
    float d = length(uv) * 2.0;
    if (d > 1.0) discard;
    float core = exp(-d * d * 6.0);
    float halo = pow(max(0.0, 1.0 - d), 2.3) * 0.5;
    vec3 col = vColor + vec3(0.45) * core;
    gl_FragColor = vec4(col, (core + halo) * vAlpha);
  }
`;

// 4. Fresnel Neural Core Shader
const NODE_FRESNEL_VERT = /* glsl */ `
  varying vec3 vNormalW;
  varying vec3 vViewDir;
  varying vec3 vLocalPos;
  void main() {
    vLocalPos = position;
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vNormalW = normalize(mat3(modelMatrix) * normal);
    vViewDir = normalize(cameraPosition - worldPos.xyz);
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const NODE_FRESNEL_FRAG = /* glsl */ `
  uniform float uTime;
  uniform vec3 uColor;
  uniform float uIntensity;
  uniform float uFade;
  varying vec3 vNormalW;
  varying vec3 vViewDir;
  varying vec3 vLocalPos;

  void main() {
    if (uFade <= 0.003) discard;
    float fresnel = pow(1.0 - abs(dot(normalize(vNormalW), normalize(vViewDir))), 2.1);
    float wave = 0.5 + 0.5 * sin(vLocalPos.y * 14.0 - uTime * 3.2);
    vec3 col = uColor * (0.48 + 0.72 * fresnel + 0.18 * wave) * uIntensity;
    float alpha = clamp(0.32 + fresnel * 0.68 * uIntensity, 0.14, 0.96) * uFade;
    gl_FragColor = vec4((col + vec3(0.24) * fresnel * uIntensity) * uFade, alpha);
  }
`;

const AMBIENT_DUST_VERT = /* glsl */ `
  attribute float aPhase;
  attribute float aScale;
  attribute vec3 aColor;
  uniform float uTime;
  uniform float uFade;
  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    vec3 p = position;
    p.y += sin(uTime * 0.32 + aPhase) * 0.25;
    p.x += cos(uTime * 0.22 + aPhase * 1.3) * 0.2;
    vColor = aColor;
    vAlpha = (0.14 + 0.16 * sin(uTime * 0.85 + aPhase * 2.0)) * uFade;
    vec4 mvPos = modelViewMatrix * vec4(p, 1.0);
    gl_PointSize = aScale * (135.0 / max(1.0, -mvPos.z));
    gl_Position = projectionMatrix * mvPos;
  }
`;

const TOKEN_Y = 0.22;

export class NeuroScene {
  private container: HTMLElement;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private renderer: THREE.WebGLRenderer;
  private css3dRenderer: CSS3DRenderer;
  private labelRenderer: LabelRenderer;
  private controls: OrbitControls;
  private raycaster = new THREE.Raycaster();
  private pointer = new THREE.Vector2();

  private clickableMap = new Map<THREE.Object3D, ClickableMeta>();
  private onSelectCallback: (el: InspectedElement | null) => void;

  private nLayers = 4;
  private nHeads = 4;
  private nExperts = 4;
  private layerY: number[] = [];
  private summitY = 15.4;
  private lmHeadPos = new THREE.Vector3(0, 14.4, 0);

  private scaffoldGroup = new THREE.Group();
  private scaffoldShelvesGroup = new THREE.Group();
  private scaffoldAttnGroup = new THREE.Group();
  private scaffoldResidualGroup = new THREE.Group();
  private scaffoldMoeGroup = new THREE.Group();
  private scaffoldSummitGroup = new THREE.Group();
  private tokenGroup = new THREE.Group();
  private tokenFeederLinesGroup = new THREE.Group();
  private memoryGroup = new THREE.Group();
  private memoryLinesGroup = new THREE.Group();
  private attnLinesGroup = new THREE.Group();
  private moeLinesGroup = new THREE.Group();
  private dynamicLinesGroup = new THREE.Group();
  private streamParticlesGroup = new THREE.Group();
  private summitGroup = new THREE.Group();
  private fxGroup = new THREE.Group();
  private compactBridgeGroup = new THREE.Group();
  // 7 modern LLM mechanism groups (individually toggleable in Слои 3D!)
  private ropeGroup = new THREE.Group();
  private gqaGroup = new THREE.Group();
  private attnMatrixGroup = new THREE.Group();
  private expertAtlasGroup = new THREE.Group();
  private samplingPlaneGroup = new THREE.Group();
  private ragGroup = new THREE.Group();
  private ragLinesGroup = new THREE.Group();
  private attributionGroup = new THREE.Group();
  private loopCoreGroup = new THREE.Group();

  // Persistent GPU particle pool, morphing flow lines & smooth token runway
  private particlePool!: PersistentParticlePool;
  private tokenRunway!: PersistentTokenRunway;
  private visionStage!: VisionStage3D;
  private agentOrbit!: AgentOrbit3D;
  private lastAgentStreamSig = '';
  private attnFlowGroup = new THREE.Group();
  private moeFlowGroup = new THREE.Group();
  private dynamicFlowGroup = new THREE.Group();
  private memoryFlowGroup = new THREE.Group();
  private ragFlowGroup = new THREE.Group();
  private summitFlowGroup = new THREE.Group();
  private loopFlowGroup = new THREE.Group();
  private attnFlowLines!: PersistentFlowLines;
  private moeFlowLines!: PersistentFlowLines;
  private dynamicFlowLines!: PersistentFlowLines;
  private memoryFlowLines!: PersistentFlowLines;
  private ragFlowLines!: PersistentFlowLines;
  private summitFlowLines!: PersistentFlowLines;
  private loopFlowLines!: PersistentFlowLines;
  private activeParticleMode: 'grow' | 'morph' = 'grow';

  // Dynamic lifecycle, smooth layer growth & collapse state
  private phase: ScenePhase = 'idle';
  private towerBuilt = false;
  private prefillStartTime = 0;
  private prefillWaveActive = false;
  private prefillLastCascadeIdx = -1;
  private prefillLastWaveBucket = -1;
  private isCollapsed = false;
  private collapseT = 0;
  private onCollapseChangeCb?: (collapsed: boolean) => void;
  private modelSummaryBadge = 'LLM · 3D-поток';

  private gridMesh: THREE.GridHelper | null = null;
  private spineMaterial: THREE.ShaderMaterial | null = null;
  private spineDrawProgress = 0;
  private layerGroups: THREE.Group[] = [];
  private layerShelvesSubs: THREE.Group[] = [];
  private layerAttnSubs: THREE.Group[] = [];
  private layerResidualSubs: THREE.Group[] = [];
  private layerMoeSubs: THREE.Group[] = [];
  private layerShaderMats: THREE.ShaderMaterial[][] = [];
  private layerLabelObjs: LabelObject[][] = [];
  private layerReveal: number[] = [];
  private layerTargetReveal: number[] = [];
  private layerNodeTargets: LayerNodeTargets[] = [];

  private summitShaderMats: THREE.ShaderMaterial[] = [];
  private summitLabelObjs: LabelObject[] = [];
  private summitReveal = 0;
  private summitTargetReveal = 0;
  private answerReveal = 0;
  private answerTargetReveal = 0;
  private answerPendingReveal = false;

  // Compact Prompt <-> Answer bridge visuals
  private compactBridgeLineMat: THREE.ShaderMaterial | null = null;
  private compactBridgeCoreMat: THREE.ShaderMaterial | null = null;
  private compactBridgeCoreMesh: THREE.Mesh | null = null;
  private compactBridgeLabel: LabelObject | null = null;

  // Active flow lines that animate uDrawProgress 0 -> 1 smoothly
  private growingFlowMats: Array<{ mat: THREE.ShaderMaterial; speed: number }> = [];
  private activeStreamsCache: BezierStreamSpec[] = [];

  private dustPoints: THREE.Points | null = null;
  private hasAnswerVisible = false;
  private isLoopedArch = false;

  private vis: SceneVisibilityConfig = {
    promptAnswer: true,
    tokens: true,
    memory: true,
    shelves: true,
    attention: true,
    residual: true,
    moe: true,
    summit: true,
    particles: true,
    labels: true,
    rope: true,
    gqa: true,
    attnMatrix: true,
    expertAtlas: true,
    samplingPlane: true,
    rag: true,
    attribution: true,
    loopCore: true,
    agents: true,
  };

  // Persistent per-layer nodes
  private shelfMaterials: THREE.ShaderMaterial[] = [];
  private layerLabels: LabelObject[] = [];
  private attnHeadMeshes: THREE.Mesh[][] = [];
  private attnOutCollectors: THREE.Mesh[] = [];
  private routerMeshes: THREE.Mesh[] = [];
  private expertCoreMeshes: THREE.Mesh[][] = [];
  private residualNodes: THREE.Mesh[] = [];
  private faultRings: THREE.Mesh[] = [];
  private lensLabels: LabelObject[] = [];
  private expertLabels: LabelObject[][] = [];

  private shaderMaterials: THREE.ShaderMaterial[] = [];
  private dustMaterial: THREE.ShaderMaterial | null = null;

  private signalOrb!: THREE.Mesh;
  private signalHalo!: THREE.Mesh;
  private slowMoLabel!: LabelObject;
  private selectionBox!: THREE.LineSegments;
  private hasActiveSelection = false;

  // 3D Spatial Prompt Input (standing on bottom platform) & 3D Summit Answer Readout (standing on top platform)
  private prompt3DObj!: CSS3DObject;
  private promptNodeDiv!: HTMLDivElement;
  private promptInputEl!: HTMLInputElement;
  private promptPlateMesh!: THREE.Mesh;
  private answer3DObj!: CSS3DObject;
  private answerNodeDiv!: HTMLDivElement;
  private answerPlateMesh!: THREE.Mesh;
  private onPromptEditCb?: (liveText: string) => void;
  private onPromptSubmitCb?: (finalText: string) => void;
  private onPromptStopCb?: () => void;
  private isGenerating3D = false;

  private clock = new THREE.Clock();
  private slowMotion = false;
  private subPhase = 0.5;
  private activeStageKind = 'embed';
  private activeStageLayer = -1;
  private lastActiveTokenPos = new THREE.Vector3(0, TOKEN_Y, 2.0);
  private chosenSpireAnchor = new THREE.Vector3(0, 15.6, 0);
  private chosenFanCtrl = new THREE.Vector3(0, 15.0, 0);

  private desiredTarget = new THREE.Vector3(-0.3, -0.35, 2.35);
  private desiredCamPos = new THREE.Vector3(-0.2, 2.5, 22.0);
  private isAnimatingTarget = false;
  private isAnimatingCamera = false;
  private userHasMovedCamera = false;
  private lastAnimTime = 0;

  constructor(container: HTMLElement, onSelect: (el: InspectedElement | null) => void) {
    this.container = container;
    this.onSelectCallback = onSelect;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x050811);
    this.scene.fog = new THREE.FogExp2(0x050811, 0.011);

    const w = container.clientWidth || window.innerWidth;
    const h = container.clientHeight || window.innerHeight;

    this.camera = new THREE.PerspectiveCamera(41, w / h, 0.1, 190);
    // Start cleanly framed on the PROMPT > platform (calm clean space until prompt is entered!)
    this.camera.position.set(-0.2, 2.5, 22.0);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.16;
    this.renderer.domElement.style.position = 'absolute';
    this.renderer.domElement.style.top = '0';
    this.renderer.domElement.style.left = '0';
    this.renderer.domElement.style.zIndex = '1';
    container.appendChild(this.renderer.domElement);

    this.css3dRenderer = new CSS3DRenderer();
    this.css3dRenderer.setSize(w, h);
    this.css3dRenderer.domElement.style.position = 'absolute';
    this.css3dRenderer.domElement.style.top = '0';
    this.css3dRenderer.domElement.style.left = '0';
    this.css3dRenderer.domElement.style.zIndex = '2';
    this.css3dRenderer.domElement.style.pointerEvents = 'none';
    container.appendChild(this.css3dRenderer.domElement);

    this.labelRenderer = new LabelRenderer();
    this.labelRenderer.setSize(w, h);
    this.labelRenderer.domElement.style.position = 'absolute';
    this.labelRenderer.domElement.style.top = '0';
    this.labelRenderer.domElement.style.left = '0';
    this.labelRenderer.domElement.style.zIndex = '3';
    this.labelRenderer.domElement.style.pointerEvents = 'none';
    container.appendChild(this.labelRenderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.065;
    this.controls.target.set(-0.3, -0.35, 2.35);
    this.controls.minDistance = 7;
    this.controls.maxDistance = 58;
    this.controls.maxPolarAngle = Math.PI * 0.58;
    this.controls.addEventListener('start', () => {
      this.userHasMovedCamera = true;
      this.isAnimatingCamera = false;
      this.isAnimatingTarget = false;
    });

    this.scene.add(new THREE.AmbientLight(0x94a3b8, 0.65));
    const dirLight = new THREE.DirectionalLight(0xffffff, 1.1);
    dirLight.position.set(10, 24, 16);
    this.scene.add(dirLight);

    this.scene.add(this.scaffoldGroup);
    this.scene.add(this.tokenGroup);
    this.scene.add(this.tokenFeederLinesGroup);
    this.scene.add(this.memoryGroup);
    this.scene.add(this.memoryLinesGroup);
    this.scene.add(this.attnLinesGroup);
    this.scene.add(this.moeLinesGroup);
    this.scene.add(this.dynamicLinesGroup);
    this.scene.add(this.streamParticlesGroup);
    this.scene.add(this.summitGroup);
    this.scene.add(this.fxGroup);
    this.scene.add(this.compactBridgeGroup);
    this.scene.add(this.ropeGroup);
    this.scene.add(this.gqaGroup);
    this.scene.add(this.attnMatrixGroup);
    this.scene.add(this.expertAtlasGroup);
    this.scene.add(this.samplingPlaneGroup);
    this.scene.add(this.ragGroup);
    this.scene.add(this.ragLinesGroup);
    this.scene.add(this.attributionGroup);
    this.scene.add(this.loopCoreGroup);
    this.scene.add(this.attnFlowGroup);
    this.scene.add(this.moeFlowGroup);
    this.scene.add(this.dynamicFlowGroup);
    this.scene.add(this.memoryFlowGroup);
    this.scene.add(this.ragFlowGroup);
    this.scene.add(this.summitFlowGroup);
    this.scene.add(this.loopFlowGroup);

    this.particlePool = new PersistentParticlePool(2400);
    this.streamParticlesGroup.add(this.particlePool.points);

    this.attnFlowLines = new PersistentFlowLines(this.attnFlowGroup);
    this.moeFlowLines = new PersistentFlowLines(this.moeFlowGroup);
    this.dynamicFlowLines = new PersistentFlowLines(this.dynamicFlowGroup);
    this.memoryFlowLines = new PersistentFlowLines(this.memoryFlowGroup);
    this.ragFlowLines = new PersistentFlowLines(this.ragFlowGroup);
    this.summitFlowLines = new PersistentFlowLines(this.summitFlowGroup);
    this.loopFlowLines = new PersistentFlowLines(this.loopFlowGroup);

    this.tokenRunway = new PersistentTokenRunway(this.tokenGroup, this.tokenFeederLinesGroup, {
      onRegisterClickable: (obj, el, pos) => this.registerClickable(obj, el, pos),
      onUnregisterClickable: (obj) => {
        this.clickableMap.delete(obj);
      },
      onSelect: (el, pos) => this.selectAndFocus(el, pos),
    });

    this.visionStage = new VisionStage3D(this.scene, {
      onRegisterClickable: (obj, el, pos, boxSize) => this.registerClickable(obj, el, pos, boxSize),
      onUnregisterClickable: (obj) => {
        this.clickableMap.delete(obj);
      },
    });

    this.agentOrbit = new AgentOrbit3D(this.scene, {
      onRegisterClickable: (obj, el, pos, boxSize) => this.registerClickable(obj, el, pos, boxSize),
      onUnregisterClickable: (obj) => {
        this.clickableMap.delete(obj);
      },
    });

    this.buildAmbientDustField();
    this.buildFxNodes();
    this.buildSpatialPromptAndAnswerNodes();
    this.buildCompactBridge();
    this.configureArchitecture(4, 4, 4);
    this.setupInteraction();
    this.lastAnimTime = this.clock.getElapsedTime();
    this.animate();
  }

  public bindCollapseHandler(onChange: (collapsed: boolean) => void): void {
    this.onCollapseChangeCb = onChange;
  }

  public getPhase(): ScenePhase {
    return this.phase;
  }

  public hasBuiltTower(): boolean {
    return this.towerBuilt || this.phase === 'prefill' || this.phase === 'active';
  }

  public getCollapsedMode(): boolean {
    return this.isCollapsed;
  }

  public setModelSummaryBadge(text: string): void {
    this.modelSummaryBadge = text;
    if (this.compactBridgeLabel) {
      const cap = this.compactBridgeLabel.element.querySelector('.bridge-meta');
      if (cap) cap.textContent = text;
    }
  }

  public setCollapsedMode(collapsed: boolean, animateCamera = true): void {
    if (this.isCollapsed === collapsed) return;
    this.isCollapsed = collapsed;
    this.clearSelection(false);
    this.syncPoolWithBridgeStreams();
    if (animateCamera) {
      this.userHasMovedCamera = false;
      this.frameCameraForCurrentState();
    }
    this.onCollapseChangeCb?.(collapsed);
  }

  public resetToIdle(clearTokens = true): void {
    this.phase = 'idle';
    this.towerBuilt = false;
    this.prefillWaveActive = false;
    this.prefillLastCascadeIdx = -1;
    this.prefillLastWaveBucket = -1;
    this.isCollapsed = false;
    this.hasAnswerVisible = false;
    this.answerPendingReveal = false;
    this.answerTargetReveal = 0;
    this.summitTargetReveal = 0;
    for (let i = 0; i < this.layerTargetReveal.length; i++) {
      this.layerTargetReveal[i] = 0;
    }
    this.activeStreamsCache = [];
    this.particlePool.retireAll();
    this.attnFlowLines.retireAll();
    this.moeFlowLines.retireAll();
    this.dynamicFlowLines.retireAll();
    this.memoryFlowLines.retireAll();
    this.ragFlowLines.retireAll();
    this.summitFlowLines.retireAll();
    this.loopFlowLines.retireAll();
    if (clearTokens) {
      this.tokenRunway.retireAll();
    }
    this.clearGroupDeep(this.dynamicLinesGroup);
    this.clearGroupDeep(this.memoryLinesGroup);
    this.clearGroupDeep(this.attnLinesGroup);
    this.clearGroupDeep(this.moeLinesGroup);
    this.clearGroupDeep(this.summitGroup);
    this.clearGroupDeep(this.ropeGroup);
    this.clearGroupDeep(this.gqaGroup);
    this.clearGroupDeep(this.attnMatrixGroup);
    this.clearGroupDeep(this.expertAtlasGroup);
    this.clearGroupDeep(this.samplingPlaneGroup);
    this.clearGroupDeep(this.ragLinesGroup);
    this.clearGroupDeep(this.attributionGroup);
    this.clearGroupDeep(this.loopCoreGroup);
    this.userHasMovedCamera = false;
    this.frameCameraForCurrentState();
    this.onCollapseChangeCb?.(false);
  }

  public setIdleIfNoConversation(): void {
    if (this.towerBuilt || this.phase === 'prefill' || this.phase === 'active') return;
    this.phase = 'idle';
    this.tokenRunway.retireAll();
    this.activeStreamsCache = [];
    this.particlePool.retireAll();
    if (!this.userHasMovedCamera) {
      this.frameCameraForCurrentState();
    }
  }

  private retireAllFlowLines(): void {
    this.attnFlowLines.retireAll();
    this.moeFlowLines.retireAll();
    this.dynamicFlowLines.retireAll();
    this.memoryFlowLines.retireAll();
    this.ragFlowLines.retireAll();
    this.summitFlowLines.retireAll();
    this.loopFlowLines.retireAll();
  }

  public ensureExpandedForTraining(): void {
    this.phase = 'active';
    this.towerBuilt = true;
    this.prefillWaveActive = false;
    this.retireAllFlowLines();
    if (this.isCollapsed) {
      this.isCollapsed = false;
      this.onCollapseChangeCb?.(false);
    }
    for (let i = 0; i < this.layerTargetReveal.length; i++) {
      this.layerTargetReveal[i] = 1;
    }
    this.summitTargetReveal = 1;
    if (!this.userHasMovedCamera) {
      this.frameCameraForCurrentState();
    }
  }

  public beginPrefillPhase(tokTrace?: TokenizationTrace): void {
    this.phase = 'prefill';
    this.prefillStartTime = this.clock.getElapsedTime();
    this.prefillLastCascadeIdx = -1;
    this.prefillLastWaveBucket = -1;

    if (tokTrace && tokTrace.tokens.length > 0) {
      this.syncTokenNodesFromTrace(tokTrace);
    }

    if (this.towerBuilt) {
      // Existing structure stays intact — softly fade prior turn beams while luminous prefill wave rises!
      this.retireAllFlowLines();
      this.prefillWaveActive = true;
      for (let i = 0; i < this.layerTargetReveal.length; i++) {
        this.layerTargetReveal[i] = 1;
      }
      this.summitTargetReveal = 1;
      if (this.hasAnswerVisible) {
        this.answerTargetReveal = 1;
      }
    } else {
      // First prompt: layers L1 -> LN -> LM Head grow sequentially right during GPU prefill!
      this.prefillWaveActive = false;
      for (let i = 0; i < this.layerTargetReveal.length; i++) {
        this.layerTargetReveal[i] = 0;
      }
      this.summitTargetReveal = 0;
      this.answerTargetReveal = 0;
    }

    this.pushPrefillStreams(this.towerBuilt ? this.nLayers : 0, 0);
    if (!this.userHasMovedCamera) {
      this.frameCameraForCurrentState();
    }
  }

  private frameCameraForCurrentState(): void {
    if (this.isCollapsed && this.hasBuiltTower()) {
      this.desiredTarget.set(-0.2, 1.05, 2.2);
      this.desiredCamPos.set(-0.1, 3.1, 22.8);
    } else if (this.phase === 'idle' || (this.phase === 'tokenizing' && !this.towerBuilt)) {
      this.desiredTarget.set(-0.3, this.phase === 'tokenizing' ? -0.05 : -0.35, 2.3);
      this.desiredCamPos.set(
        -0.2,
        this.phase === 'tokenizing' ? 2.95 : 2.5,
        this.phase === 'tokenizing' ? 24.0 : 22.0,
      );
    } else {
      const midY = (this.summitY + 2.8) * 0.48;
      this.desiredTarget.set(0, midY, 0);
      this.desiredCamPos.set(0.3, midY + 0.6, 30.5 + (this.nLayers > 4 ? 5.5 : 0));
    }
    this.isAnimatingTarget = true;
    this.isAnimatingCamera = true;
  }

  private buildCompactBridge(): void {
    this.clearGroupDeep(this.compactBridgeGroup);
    const p0 = new THREE.Vector3(-0.35, -0.58, 2.58);
    const p1 = new THREE.Vector3(-0.15, 1.25, 2.45);
    const p2 = new THREE.Vector3(0.0, 2.95, 1.85);
    const pts = new THREE.QuadraticBezierCurve3(p0, p1, p2).getPoints(28);
    const line = this.createFlowLine(pts, new THREE.Color(0x38bdf8), new THREE.Color(0xf59e0b), {
      speed: 0.72,
      density: 2.0,
      baseAlpha: 0.28,
      pulseAlpha: 0.78,
      startProgress: 1.0,
    });
    this.compactBridgeLineMat = line.material as THREE.ShaderMaterial;
    this.compactBridgeLineMat.uniforms.uFade.value = 0;
    this.compactBridgeGroup.add(line);

    const coreMat = this.makeFresnelMaterial(new THREE.Color(0x38bdf8), 1.05);
    coreMat.uniforms.uFade.value = 0;
    this.compactBridgeCoreMat = coreMat;
    const core = new THREE.Mesh(new THREE.OctahedronGeometry(0.24, 1), coreMat);
    core.position.set(-0.15, 1.2, 2.36);
    this.compactBridgeCoreMesh = core;
    this.compactBridgeGroup.add(core);

    const pillHtml = `
      <div class="bridge-expand-pill" title="Нажмите, чтобы развернуть все слои и потоки 3D">
        <span class="bridge-dot"></span>
        <span class="bridge-meta">${this.modelSummaryBadge}</span>
        <span class="bridge-cta">Развернуть ↕</span>
      </div>
    `;
    const lbl = this.createHtmlLabel(pillHtml, '', () => {
      this.setCollapsedMode(false, true);
    });
    lbl.position.set(-0.15, 1.2, 2.38);
    lbl.element.style.opacity = '0';
    lbl.element.style.pointerEvents = 'none';
    this.compactBridgeLabel = lbl;
    this.compactBridgeGroup.add(lbl);
    this.compactBridgeGroup.visible = false;
  }

  private buildBridgeStreams(): BezierStreamSpec[] {
    const p0 = new THREE.Vector3(-0.35, -0.58, 2.58);
    const p1 = new THREE.Vector3(-0.15, 1.25, 2.45);
    const p2 = new THREE.Vector3(0.0, 2.95, 1.85);
    return [
      {
        key: 'compact:bridge:main',
        p0,
        p1,
        p2,
        colorA: new THREE.Color(0x38bdf8),
        colorB: new THREE.Color(0xf59e0b),
        count: 58,
        speed: 0.56,
        size: 1.95,
        spread: 0.14,
        isBridge: true,
      },
      {
        key: 'compact:bridge:left',
        p0: new THREE.Vector3(-1.45, -0.58, 2.58),
        p1: new THREE.Vector3(-0.85, 1.2, 2.48),
        p2: new THREE.Vector3(-0.55, 2.95, 1.88),
        colorA: new THREE.Color(0x2563eb),
        colorB: new THREE.Color(0x2dd4bf),
        count: 32,
        speed: 0.48,
        size: 1.65,
        spread: 0.1,
        isBridge: true,
      },
      {
        key: 'compact:bridge:right',
        p0: new THREE.Vector3(0.85, -0.58, 2.58),
        p1: new THREE.Vector3(0.55, 1.2, 2.48),
        p2: new THREE.Vector3(0.55, 2.95, 1.88),
        colorA: new THREE.Color(0x2dd4bf),
        colorB: new THREE.Color(0xf97316),
        count: 32,
        speed: 0.52,
        size: 1.65,
        spread: 0.1,
        isBridge: true,
      },
    ];
  }

  public setVisionImage(info: VisionInitInfo | null): void {
    this.visionStage.setVisionImage(info);
    if (info && !this.userHasMovedCamera && this.phase === 'idle') {
      // Gently widen framing so both the 3D Vision Plate (left) and PROMPT > (center) shine cleanly
      this.desiredTarget.set(-3.2, 1.0, 2.4);
      this.desiredCamPos.set(-3.6, 3.8, 25.5);
      this.isAnimatingTarget = true;
      this.isAnimatingCamera = true;
    }
    this.syncPoolWithBridgeStreams();
  }

  public clearVisionImage(): void {
    this.visionStage.clear();
    this.syncPoolWithBridgeStreams();
  }

  public setAgentState(state: AgentSceneState, autoFrame = false): void {
    this.agentOrbit.setState(state);
    if (state.visible && !this.towerBuilt) {
      this.ensureExpandedForTraining();
    }
    if (state.visible && (autoFrame || (!this.userHasMovedCamera && this.phase !== 'idle'))) {
      this.desiredTarget.set(0.1, 6.2, 1.3);
      this.desiredCamPos.set(0.2, 9.6, 33.8);
      this.isAnimatingTarget = true;
      this.isAnimatingCamera = true;
    }
    this.lastAgentStreamSig = '';
    this.syncPoolWithBridgeStreams();
  }

  public getAgentState(): AgentSceneState {
    return this.agentOrbit.getState();
  }

  private syncPoolWithBridgeStreams(): void {
    const visStreams = this.visionStage ? this.visionStage.getParticleStreams() : [];
    const agentStreams = this.agentOrbit ? this.agentOrbit.getParticleStreams() : [];
    const combined = this.isCollapsed
      ? [...this.activeStreamsCache, ...this.buildBridgeStreams()]
      : [...this.activeStreamsCache, ...visStreams, ...agentStreams];
    this.particlePool.setStreams(combined, this.activeParticleMode);
  }

  public bindPromptHandlers(
    onLiveEdit: (text: string) => void,
    onSubmit: (text: string) => void,
  ): void {
    this.onPromptEditCb = onLiveEdit;
    this.onPromptSubmitCb = onSubmit;
  }

  public setPromptInputText(text: string, force = false): void {
    if (!this.promptInputEl) return;
    if (force || document.activeElement !== this.promptInputEl) {
      this.promptInputEl.value = text;
      this.promptInputEl.title = text;
      if (document.activeElement !== this.promptInputEl) {
        this.promptInputEl.scrollLeft = 0;
      }
    }
    this.promptNodeDiv?.classList.toggle('has-prompt', text.trim().length > 0);
  }

  public setGeneratingState(generating: boolean, onStop?: () => void): void {
    this.isGenerating3D = generating;
    this.onPromptStopCb = onStop;
    const btn = this.promptNodeDiv?.querySelector('button') as HTMLButtonElement | null;
    if (!btn) return;
    if (generating) {
      btn.textContent = '■ Стоп';
      btn.classList.add('generating');
    } else {
      btn.textContent = 'Запуск';
      btn.classList.remove('generating');
    }
  }

  public setVisibilityConfig(cfg: SceneVisibilityConfig): void {
    this.vis = { ...cfg };
    this.applyVisibility();
  }

  private applyVisibility(): void {
    const v = this.vis;
    this.tokenGroup.visible = v.tokens;
    this.tokenFeederLinesGroup.visible = v.tokens;
    this.memoryGroup.visible = v.memory;
    this.memoryLinesGroup.visible = v.memory;
    this.memoryFlowGroup.visible = v.memory;
    this.scaffoldShelvesGroup.visible = v.shelves;
    this.scaffoldAttnGroup.visible = v.attention;
    this.attnLinesGroup.visible = v.attention;
    this.attnFlowGroup.visible = v.attention;
    this.scaffoldResidualGroup.visible = v.residual;
    this.scaffoldMoeGroup.visible = v.moe;
    this.moeLinesGroup.visible = v.moe;
    this.moeFlowGroup.visible = v.moe;
    this.scaffoldSummitGroup.visible = v.summit;
    this.summitGroup.visible = v.summit;
    this.summitFlowGroup.visible = v.summit;
    this.streamParticlesGroup.visible = v.particles;
    if (this.dustPoints) this.dustPoints.visible = v.particles;

    for (let l = 0; l < this.layerGroups.length; l++) {
      if (this.layerShelvesSubs[l]) this.layerShelvesSubs[l].visible = v.shelves;
      if (this.layerAttnSubs[l]) this.layerAttnSubs[l].visible = v.attention;
      if (this.layerResidualSubs[l]) this.layerResidualSubs[l].visible = v.residual;
      if (this.layerMoeSubs[l]) this.layerMoeSubs[l].visible = v.moe;
    }

    // 7 modern LLM mechanism groups
    this.ropeGroup.visible = v.rope;
    this.gqaGroup.visible = v.gqa;
    this.attnMatrixGroup.visible = v.attnMatrix;
    this.expertAtlasGroup.visible = v.expertAtlas;
    this.samplingPlaneGroup.visible = v.samplingPlane && v.summit;
    this.ragGroup.visible = v.rag;
    this.ragLinesGroup.visible = v.rag;
    this.ragFlowGroup.visible = v.rag;
    this.attributionGroup.visible = v.attribution;
    this.loopCoreGroup.visible = v.loopCore;
    this.loopFlowGroup.visible = v.loopCore;
    this.agentOrbit?.setLabelsVisible(v.labels);

    if (this.prompt3DObj && this.promptPlateMesh) {
      this.prompt3DObj.visible = v.promptAnswer;
      this.promptPlateMesh.visible = v.promptAnswer;
    }
    if (this.answer3DObj && this.answerPlateMesh) {
      const showAns = v.promptAnswer && this.hasAnswerVisible && this.answerReveal > 0.01;
      this.answer3DObj.visible = showAns;
      this.answerPlateMesh.visible = showAns;
    }
    if (this.labelRenderer?.domElement) {
      this.labelRenderer.domElement.style.display = v.labels ? '' : 'none';
    }
  }

  public update3DAnswerReadout(opts: {
    tokens: string[];
    activeStepIdx: number;
    fullAnswer: string;
    partialAnswer?: string;
    isFault: boolean;
    healthyAnswer?: string | null;
    visible?: boolean;
    isStreaming?: boolean;
  }): void {
    const show = opts.visible ?? true;
    this.hasAnswerVisible = show;
    if (!show) {
      this.answerPendingReveal = false;
      this.answerTargetReveal = 0;
      return;
    }

    // During initial first-time tower growth, let the answer emerge smoothly once the summit begins appearing
    // (or immediately once real tokens arrive or when the tower is already built!)
    const hasTokens = opts.tokens.length > 0 || Boolean(opts.fullAnswer);
    if (this.towerBuilt || hasTokens || this.summitReveal > 0.35 || this.isCollapsed) {
      this.answerTargetReveal = 1;
      this.answerPendingReveal = false;
    } else {
      this.answerPendingReveal = true;
    }

    const wrap = this.answerNodeDiv;
    wrap.className = `scene-answer-node ${opts.isFault ? 'fault' : ''}`;

    const esc = (s: string) =>
      s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

    // Assemble progressive token readout using UTF-8 decoded partialAnswer so multi-token emojis (😊) render cleanly!
    let bodyHtml = '';
    if (opts.isStreaming && opts.tokens.length === 0 && !opts.fullAnswer) {
      bodyHtml = `<span style="color:#7dd3fc;font-size:13.5px;">⚡ Проход контекста по 48 слоям (128 экспертов)...</span><span class="live-caret">▍</span>`;
    } else if (opts.isStreaming) {
      bodyHtml = `<span>${esc(opts.fullAnswer || '…')}</span><span class="live-caret">▍</span>`;
    } else if (opts.partialAnswer !== undefined && opts.fullAnswer) {
      const revealed = opts.partialAnswer;
      const pending = opts.fullAnswer.startsWith(revealed)
        ? opts.fullAnswer.slice(revealed.length)
        : '';
      bodyHtml = `<span>${esc(revealed || '…')}</span>${
        pending ? `<span class="scene-answer-pending">${esc(pending)}</span>` : ''
      }`;
    } else {
      bodyHtml = esc(opts.fullAnswer || '…');
    }

    const capText = opts.isStreaming
      ? '⚡ СИНТЕЗ ОТВЕТА DK NEURO (LIVE GPU)...'
      : opts.isFault
        ? '⚡ Ответ DK NEURO (поломка)'
        : 'Ответ DK NEURO';

    wrap.innerHTML = `
      <div class="scene-answer-cap">${capText}</div>
      <div class="scene-answer-body">${bodyHtml}</div>
      ${
        opts.isFault && opts.healthyAnswer
          ? `<div class="scene-answer-healthy">Норма в весах: ${esc(opts.healthyAnswer)}</div>`
          : ''
      }
    `;
  }

  private buildSpatialPromptAndAnswerNodes(): void {
    const CSS3D_WORLD_SCALE = 0.017;

    // 1) 3D Frosted Cryo-Glass Platform + True 3D Standing Interactive Prompt Input!
    const promptPlateY = -1.22;
    const promptPlateZ = 2.75;
    const promptPlateX = -0.4;

    const pPlateMat = new THREE.ShaderMaterial({
      vertexShader: FROSTED_SHELF_VERT,
      fragmentShader: FROSTED_SHELF_FRAG,
      uniforms: {
        uTint: { value: new THREE.Color(0x2563eb) },
        uActiveBoost: { value: 0.85 },
        uTime: { value: 0 },
        uFade: { value: 1.0 },
      },
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.promptPlateMesh = new THREE.Mesh(new THREE.PlaneGeometry(13.0, 2.2), pPlateMat);
    this.promptPlateMesh.rotation.x = -Math.PI / 2;
    this.promptPlateMesh.position.set(promptPlateX, promptPlateY, promptPlateZ);
    this.fxGroup.add(this.promptPlateMesh);

    const pAnchor = document.createElement('div');
    pAnchor.className = 'css3d-anchor';
    const pWrap = document.createElement('div');
    pWrap.className = 'scene-prompt-node';
    pWrap.innerHTML = `
      <span class="scene-prompt-prefix">PROMPT &gt;</span>
      <input
        type="text"
        class="scene-prompt-input"
        value=""
        placeholder="Введите запрос — диалог сохраняется в 3D-памяти KV-Cache..."
      />
      <button type="button" class="scene-prompt-btn">Запуск</button>
    `;
    pAnchor.appendChild(pWrap);
    this.promptNodeDiv = pWrap;

    // Prevent OrbitControls / Raycaster from hijacking clicks or typing inside the 3D input!
    ['pointerdown', 'pointerup', 'mousedown', 'click', 'dblclick', 'wheel', 'keydown'].forEach(
      (evName) => {
        pWrap.addEventListener(evName, (ev) => ev.stopPropagation());
      },
    );

    const inp = pWrap.querySelector('input') as HTMLInputElement;
    const btn = pWrap.querySelector('button') as HTMLButtonElement;
    this.promptInputEl = inp;

    inp.addEventListener('input', () => {
      this.promptNodeDiv?.classList.toggle('has-prompt', inp.value.trim().length > 0);
      if (this.onPromptEditCb) this.onPromptEditCb(inp.value);
    });
    inp.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && inp.value.trim() && this.onPromptSubmitCb) {
        const submitted = inp.value.trim();
        inp.blur();
        this.onPromptSubmitCb(submitted);
      }
    });
    btn.addEventListener('click', () => {
      if (this.isGenerating3D && this.onPromptStopCb) {
        this.onPromptStopCb();
        return;
      }
      if (inp.value.trim() && this.onPromptSubmitCb) {
        const submitted = inp.value.trim();
        inp.blur();
        this.onPromptSubmitCb(submitted);
      }
    });

    this.prompt3DObj = new CSS3DObject(pAnchor);
    this.prompt3DObj.scale.setScalar(CSS3D_WORLD_SCALE);
    // Standing upright in true 3D space with bottom edge resting directly on promptPlateMesh!
    this.prompt3DObj.position.set(promptPlateX, promptPlateY + 0.03, promptPlateZ);
    this.fxGroup.add(this.prompt3DObj);

    // 2) 3D Summit Answer Frosted Glass Platform + True 3D Standing Answer Hologram!
    const aPlateMat = new THREE.ShaderMaterial({
      vertexShader: FROSTED_SHELF_VERT,
      fragmentShader: FROSTED_SHELF_FRAG,
      uniforms: {
        uTint: { value: new THREE.Color(0xf59e0b) },
        uActiveBoost: { value: 0.9 },
        uTime: { value: 0 },
        uFade: { value: 0.0 },
      },
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.answerPlateMesh = new THREE.Mesh(new THREE.PlaneGeometry(11.6, 2.3), aPlateMat);
    this.answerPlateMesh.rotation.x = -Math.PI / 2;
    this.fxGroup.add(this.answerPlateMesh);

    const aAnchor = document.createElement('div');
    aAnchor.className = 'css3d-anchor';
    const aWrap = document.createElement('div');
    aWrap.className = 'scene-answer-node';
    aWrap.innerHTML = `<div class="scene-answer-cap">Ответ DK NEURO</div><div class="scene-answer-body">…</div>`;
    aAnchor.appendChild(aWrap);
    this.answerNodeDiv = aWrap;

    this.answer3DObj = new CSS3DObject(aAnchor);
    this.answer3DObj.scale.setScalar(CSS3D_WORLD_SCALE);
    this.answer3DObj.visible = false;
    this.answerPlateMesh.visible = false;
    this.fxGroup.add(this.answer3DObj);
  }

  public setSlowMotion(enabled: boolean): void {
    this.slowMotion = enabled;
    this.signalOrb.visible = enabled;
    this.signalHalo.visible = enabled;
    this.slowMoLabel.element.style.opacity = enabled ? '1' : '0';
  }

  public updateSlowMoSubPhase(subPhase: number, caption: string): void {
    this.subPhase = subPhase;
    if (this.slowMotion) {
      this.slowMoLabel.element.textContent = caption;
      this.slowMoLabel.element.style.opacity = caption ? '1' : '0';
      this.updateSignalTrajectory(subPhase);
    }
  }

  public configureArchitecture(nLayers: number, nHeads: number, nExperts: number): void {
    if (
      this.layerY.length === nLayers &&
      this.nHeads === nHeads &&
      this.nExperts === nExperts
    ) {
      return;
    }
    this.nLayers = nLayers;
    this.nHeads = nHeads;
    this.nExperts = nExperts;

    const stepH = nLayers <= 4 ? 2.85 : 2.25;
    this.layerY = Array.from({ length: nLayers }, (_, i) => 2.95 + i * stepH);
    this.summitY = (this.layerY[nLayers - 1] ?? 11.5) + 3.2;
    this.lmHeadPos.set(0, this.summitY - 0.95, 0);

    if (this.answer3DObj && this.answerPlateMesh) {
      const ansPlateY = this.summitY + 3.45;
      this.answerPlateMesh.position.set(0, ansPlateY, 0);
      // Bottom edge of 3D Answer Hologram stands directly ON the frosted glass platform!
      this.answer3DObj.position.set(0, ansPlateY + 0.03, 0);
    }

    this.clearGroupDeep(this.scaffoldGroup);
    this.shelfMaterials = [];
    this.layerLabels = [];
    this.attnHeadMeshes = [];
    this.attnOutCollectors = [];
    this.routerMeshes = [];
    this.expertCoreMeshes = [];
    this.residualNodes = [];
    this.faultRings = [];
    this.lensLabels = [];
    this.expertLabels = [];
    this.shaderMaterials = [];
    this.growingFlowMats = [];
    this.layerGroups = [];
    this.layerShelvesSubs = [];
    this.layerAttnSubs = [];
    this.layerResidualSubs = [];
    this.layerMoeSubs = [];
    this.layerShaderMats = [];
    this.layerLabelObjs = [];
    this.summitShaderMats = [];
    this.summitLabelObjs = [];

    const initialReveal = this.towerBuilt ? 1 : 0;
    this.layerReveal = Array.from({ length: nLayers }, () => initialReveal);
    this.layerTargetReveal = Array.from({ length: nLayers }, () => initialReveal);
    this.summitReveal = initialReveal;
    this.summitTargetReveal = initialReveal;
    this.spineDrawProgress = initialReveal;
    this.layerNodeTargets = Array.from({ length: nLayers }, (_, l) => {
      const col = getThermalColor((l + 1) / (nLayers + 1));
      return {
        shelfBoost: 0.25,
        resIntensity: 0.45,
        resColor: col.clone(),
        routerIntensity: 0.45,
        routerColor: col.clone(),
        headIntensities: Array.from({ length: nHeads }, () => 0.4),
        headColors: Array.from({ length: nHeads }, () => col.clone()),
        expertIntensities: Array.from({ length: nExperts }, () => 0.25),
        expertScales: Array.from({ length: nExperts }, () => 0.78),
        expertColors: Array.from({ length: nExperts }, () => col.clone()),
      };
    });

    this.buildArchitectureScaffold();
    if (this.isLoopedArch) {
      this.setLoopedArchMode(true);
    }
  }

  private buildAmbientDustField(): void {
    const count = 480;
    const positions = new Float32Array(count * 3);
    const phases = new Float32Array(count);
    const scales = new Float32Array(count);
    const colors = new Float32Array(count * 3);

    for (let i = 0; i < count; i++) {
      const x = (Math.random() - 0.5) * 28;
      const y = Math.random() * 20.0 - 0.5;
      const z = (Math.random() - 0.5) * 15;
      positions[i * 3] = x;
      positions[i * 3 + 1] = y;
      positions[i * 3 + 2] = z;
      phases[i] = Math.random() * Math.PI * 2;
      scales[i] = 0.4 + Math.random() * 0.95;

      const c = getThermalColor(Math.max(0, Math.min(1, y / 18.0)));
      colors[i * 3] = c.r;
      colors[i * 3 + 1] = c.g;
      colors[i * 3 + 2] = c.b;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('aPhase', new THREE.BufferAttribute(phases, 1));
    geo.setAttribute('aScale', new THREE.BufferAttribute(scales, 1));
    geo.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));

    this.dustMaterial = new THREE.ShaderMaterial({
      vertexShader: AMBIENT_DUST_VERT,
      fragmentShader: STREAM_PARTICLE_FRAG,
      uniforms: { uTime: { value: 0 }, uFade: { value: 0.28 } },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    this.dustPoints = new THREE.Points(geo, this.dustMaterial);
    this.dustPoints.visible = this.vis.particles;
    this.fxGroup.add(this.dustPoints);
  }

  private buildFxNodes(): void {
    const orbMat = new THREE.ShaderMaterial({
      vertexShader: NODE_FRESNEL_VERT,
      fragmentShader: NODE_FRESNEL_FRAG,
      uniforms: {
        uTime: { value: 0 },
        uColor: { value: new THREE.Color(0xfef08a) },
        uIntensity: { value: 1.4 },
        uFade: { value: 1.0 },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.signalOrb = new THREE.Mesh(new THREE.SphereGeometry(0.085, 18, 18), orbMat);
    this.signalHalo = new THREE.Mesh(
      new THREE.SphereGeometry(0.18, 18, 18),
      new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.2,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    // Visible only in Slow Motion as a labelled curve-riding wave packet (never an orphan floating sphere!)
    this.signalOrb.visible = false;
    this.signalHalo.visible = false;
    this.fxGroup.add(this.signalOrb);
    this.fxGroup.add(this.signalHalo);

    this.slowMoLabel = this.createTextLabel('', 'txt-slowmo');
    this.slowMoLabel.element.style.opacity = '0';
    this.fxGroup.add(this.slowMoLabel);

    this.selectionBox = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1)),
      new THREE.LineBasicMaterial({
        color: 0x7dd3fc,
        transparent: true,
        opacity: 0,
      }),
    );
    this.selectionBox.visible = false;
    this.fxGroup.add(this.selectionBox);
  }

  private makeFresnelMaterial(color: THREE.Color, intensity = 1.0): THREE.ShaderMaterial {
    const mat = new THREE.ShaderMaterial({
      vertexShader: NODE_FRESNEL_VERT,
      fragmentShader: NODE_FRESNEL_FRAG,
      uniforms: {
        uTime: { value: 0 },
        uColor: { value: color.clone() },
        uIntensity: { value: intensity },
        uFade: { value: 1.0 },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.shaderMaterials.push(mat);
    return mat;
  }

  private makeFrostedShelfMaterial(tint: THREE.Color): THREE.ShaderMaterial {
    const mat = new THREE.ShaderMaterial({
      vertexShader: FROSTED_SHELF_VERT,
      fragmentShader: FROSTED_SHELF_FRAG,
      uniforms: {
        uTint: { value: tint.clone() },
        uActiveBoost: { value: 0.3 },
        uTime: { value: 0 },
        uFade: { value: 1.0 },
      },
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.shaderMaterials.push(mat);
    this.shelfMaterials.push(mat);
    return mat;
  }

  private createFlowLine(
    points: THREE.Vector3[],
    colorA: THREE.Color,
    colorB: THREE.Color,
    opts?: {
      speed?: number;
      density?: number;
      baseAlpha?: number;
      pulseAlpha?: number;
      startProgress?: number;
      drawSpeed?: number;
    },
  ): THREE.Line {
    const geo = new THREE.BufferGeometry().setFromPoints(points);
    const n = points.length;
    const prog = new Float32Array(n);
    for (let i = 0; i < n; i++) prog[i] = n > 1 ? i / (n - 1) : 0;
    geo.setAttribute('aProgress', new THREE.BufferAttribute(prog, 1));

    const startProg = opts?.startProgress ?? 1.0;
    const mat = new THREE.ShaderMaterial({
      vertexShader: FLOW_LINE_VERT,
      fragmentShader: FLOW_LINE_FRAG,
      uniforms: {
        uTime: { value: this.clock.getElapsedTime() },
        uSpeed: { value: opts?.speed ?? 0.9 },
        uDensity: { value: opts?.density ?? 2.0 },
        uBaseAlpha: { value: opts?.baseAlpha ?? 0.22 },
        uPulseAlpha: { value: opts?.pulseAlpha ?? 0.72 },
        uDrawProgress: { value: startProg },
        uFade: { value: 1.0 },
        uColorA: { value: colorA.clone() },
        uColorB: { value: colorB.clone() },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.shaderMaterials.push(mat);
    if (startProg < 0.999) {
      this.growingFlowMats.push({ mat, speed: opts?.drawSpeed ?? 2.6 });
    }
    return new THREE.Line(geo, mat);
  }

  private buildBezierStreamParticles(
    streams: BezierStreamSpec[],
    mode: 'grow' | 'morph' = 'morph',
  ): void {
    this.activeStreamsCache = streams;
    this.activeParticleMode = mode;
    this.syncPoolWithBridgeStreams();
  }

  private registerClickable(
    obj: THREE.Object3D,
    element: InspectedElement,
    focusPos: THREE.Vector3,
    boxSize?: THREE.Vector3,
    boxEuler?: THREE.Euler,
  ): void {
    this.clickableMap.set(obj, {
      element,
      focusPos: focusPos.clone(),
      boxSize: boxSize?.clone(),
      boxEuler: boxEuler?.clone(),
    });
  }

  private createTextLabel(text: string, className: string, onClick?: () => void): LabelObject {
    const div = document.createElement('div');
    div.className = `scene-txt ${className}`;
    div.textContent = text;
    if (onClick) {
      div.style.pointerEvents = 'auto';
      div.style.cursor = 'pointer';
      div.addEventListener('click', (e) => {
        e.stopPropagation();
        onClick();
      });
    }
    return new LabelObject(div);
  }

  private createHtmlLabel(html: string, className: string, onClick?: () => void): LabelObject {
    const div = document.createElement('div');
    div.className = `scene-txt ${className}`;
    div.innerHTML = html;
    if (onClick) {
      div.style.pointerEvents = 'auto';
      div.style.cursor = 'pointer';
      div.addEventListener('click', (e) => {
        e.stopPropagation();
        onClick();
      });
    }
    return new LabelObject(div);
  }

  private getHeadPosition(layerIdx: number, headIdx: number): THREE.Vector3 {
    const y = this.layerY[layerIdx];
    const spanX = 2.15;
    const hx = -5.65 + (this.nHeads > 1 ? (headIdx / (this.nHeads - 1)) * spanX : 0);
    // Stagger heads subtly along Z in a clean crescent so rays to H1..H4 never overlap!
    const normH = this.nHeads > 1 ? headIdx / (this.nHeads - 1) - 0.5 : 0;
    const hz = normH * 1.45;
    return new THREE.Vector3(hx, y, hz);
  }

  private buildArchitectureScaffold(): void {
    this.scaffoldShelvesGroup = new THREE.Group();
    this.scaffoldAttnGroup = new THREE.Group();
    this.scaffoldResidualGroup = new THREE.Group();
    this.scaffoldMoeGroup = new THREE.Group();
    this.scaffoldSummitGroup = new THREE.Group();
    this.scaffoldGroup.add(
      this.scaffoldShelvesGroup,
      this.scaffoldAttnGroup,
      this.scaffoldResidualGroup,
      this.scaffoldMoeGroup,
      this.scaffoldSummitGroup,
    );

    const grid = new THREE.GridHelper(34, 34, 0x111a2e, 0x090f1d);
    grid.position.y = -0.22;
    const gridMat = grid.material as THREE.Material;
    gridMat.transparent = true;
    gridMat.opacity = this.towerBuilt ? 0.72 : 0.24;
    this.gridMesh = grid;
    this.scaffoldGroup.add(grid);

    // Central Residual Spine terminating cleanly at LM Head Distributor Node
    const spineSegs = 40;
    const spinePts: THREE.Vector3[] = [];
    for (let i = 0; i <= spineSegs; i++) {
      const y = TOKEN_Y + (i / spineSegs) * (this.lmHeadPos.y - TOKEN_Y);
      spinePts.push(new THREE.Vector3(0, y, 0));
    }
    const spineLine = this.createFlowLine(
      spinePts,
      getThermalColor(0.05),
      getThermalColor(0.96),
      {
        speed: 0.65,
        density: 3.0,
        baseAlpha: 0.36,
        pulseAlpha: 0.58,
        startProgress: this.towerBuilt ? 1.0 : 0.0,
      },
    );
    this.spineMaterial = spineLine.material as THREE.ShaderMaterial;
    // Spine draw progress is driven explicitly by layer growth/reveal in animate(), so remove from generic auto-grow list
    this.growingFlowMats = this.growingFlowMats.filter((item) => item.mat !== this.spineMaterial);
    this.spineMaterial.uniforms.uDrawProgress.value = this.towerBuilt ? 1.0 : 0.0;
    this.spineMaterial.uniforms.uFade.value = this.towerBuilt ? 1.0 : 0.0;
    this.scaffoldResidualGroup.add(spineLine);

    const spineHit = new THREE.Mesh(
      new THREE.CylinderGeometry(0.22, 0.22, this.lmHeadPos.y - TOKEN_Y, 8),
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    spineHit.position.set(0, (this.lmHeadPos.y + TOKEN_Y) / 2, 0);
    this.scaffoldResidualGroup.add(spineHit);
    this.registerClickable(
      spineHit,
      { kind: 'residual', label: 'Остаточный поток (Residual Stream)' },
      new THREE.Vector3(0, 7.5, 0),
    );

    // Summit LM Head Distributor Prism at exact top of Residual Spine
    const lmMat = this.makeFresnelMaterial(getThermalColor(0.98), 1.25);
    lmMat.uniforms.uFade.value = this.summitReveal;
    this.summitShaderMats.push(lmMat);
    const lmMesh = new THREE.Mesh(new THREE.OctahedronGeometry(0.22, 0), lmMat);
    lmMesh.position.copy(this.lmHeadPos);
    this.scaffoldSummitGroup.add(lmMesh);
    this.registerClickable(
      lmMesh,
      { kind: 'sampling', label: 'LM Head · Проекция в словарь' },
      this.lmHeadPos,
    );
    const lmLbl = this.createTextLabel('LM Head', 'txt-sub');
    lmLbl.element.style.color = '#fb7185';
    lmLbl.element.dataset.baseOpacity = '0.92';
    lmLbl.element.style.opacity = String(this.summitReveal * 0.92);
    lmLbl.position.set(0.72, this.lmHeadPos.y - 0.05, 0);
    this.scaffoldSummitGroup.add(lmLbl);
    this.summitLabelObjs.push(lmLbl);
    this.scaffoldSummitGroup.visible = this.summitReveal > 0.01 && this.vis.summit;

    // Frosted Glass Shelf geometry shared per layer
    const shelfGeo = new THREE.PlaneGeometry(15.4, 5.2);

    for (let l = 0; l < this.nLayers; l++) {
      const y = this.layerY[l];
      const tNorm = (l + 1) / (this.nLayers + 1);
      const layerCol = getThermalColor(tNorm);
      const layerHex = `#${layerCol.getHexString()}`;
      const initFade = this.layerReveal[l] ?? 0;

      const layerRoot = new THREE.Group();
      const shelvesSub = new THREE.Group();
      const attnSub = new THREE.Group();
      const residualSub = new THREE.Group();
      const moeSub = new THREE.Group();
      layerRoot.add(shelvesSub, attnSub, residualSub, moeSub);
      layerRoot.visible = initFade > 0.005;
      this.scaffoldGroup.add(layerRoot);

      this.layerGroups.push(layerRoot);
      this.layerShelvesSubs.push(shelvesSub);
      this.layerAttnSubs.push(attnSub);
      this.layerResidualSubs.push(residualSub);
      this.layerMoeSubs.push(moeSub);

      const matsForLayer: THREE.ShaderMaterial[] = [];
      const labelsForLayer: LabelObject[] = [];
      this.layerShaderMats.push(matsForLayer);
      this.layerLabelObjs.push(labelsForLayer);

      const trackMat = (m: THREE.ShaderMaterial): THREE.ShaderMaterial => {
        m.uniforms.uFade.value = initFade;
        matsForLayer.push(m);
        return m;
      };
      const trackLbl = (lbl: LabelObject, baseOp = 0.9): LabelObject => {
        lbl.element.dataset.baseOpacity = String(baseOp);
        lbl.element.style.opacity = String(baseOp * initFade);
        labelsForLayer.push(lbl);
        return lbl;
      };

      // Frosted Matte Glass Shelf with subtle specular reflex
      const shelfMat = trackMat(this.makeFrostedShelfMaterial(layerCol));
      const shelf = new THREE.Mesh(shelfGeo, shelfMat);
      shelf.rotation.x = -Math.PI / 2;
      shelf.position.set(0, y - 0.28, 0);
      shelvesSub.add(shelf);

      const layerLbl = trackLbl(this.createTextLabel(`L${l + 1}`, 'txt-layer'), 0.95);
      layerLbl.element.style.color = layerHex;
      layerLbl.position.set(-7.15, y - 0.12, 2.25);
      shelvesSub.add(layerLbl);
      this.layerLabels.push(layerLbl);

      // 1) Multi-Head Self-Attention Array (staggered in X & Z with exact W_O collector!)
      const woPos = new THREE.Vector3(-2.15, y, 0);
      const woMesh = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.13, 0),
        trackMat(this.makeFresnelMaterial(layerCol, 0.9)),
      );
      woMesh.position.copy(woPos);
      attnSub.add(woMesh);
      this.attnOutCollectors.push(woMesh);

      const headRow: THREE.Mesh[] = [];
      for (let h = 0; h < this.nHeads; h++) {
        const hPos = this.getHeadPosition(l, h);
        const hMat = trackMat(this.makeFresnelMaterial(layerCol, 0.85));
        const hMesh = new THREE.Mesh(new THREE.OctahedronGeometry(0.2, 0), hMat);
        hMesh.position.copy(hPos);
        attnSub.add(hMesh);
        this.registerClickable(
          hMesh,
          {
            kind: 'attention',
            layerIdx: l,
            label: `Слой ${l + 1} · Голова внимания H${h + 1}`,
          },
          hPos,
        );
        headRow.push(hMesh);

        // Individual H1..H4 micro-label right above each head
        const hTag = trackLbl(
          this.createTextLabel(`H${h + 1}`, 'txt-head-id', () => {
            this.selectAndFocus(
              {
                kind: 'attention',
                layerIdx: l,
                label: `Слой ${l + 1} · Голова внимания H${h + 1}`,
              },
              hPos,
            );
          }),
          0.88,
        );
        hTag.element.style.color = layerHex;
        hTag.position.set(hPos.x, hPos.y + 0.34, hPos.z);
        attnSub.add(hTag);

        // Exact curved output filament from THIS Head's center -> W_O Collector (-2.15, y, 0)!
        const midOut = new THREE.Vector3((hPos.x + woPos.x) * 0.5, y + 0.06, hPos.z * 0.45);
        const headToWo = this.createFlowLine(
          new THREE.QuadraticBezierCurve3(hPos, midOut, woPos).getPoints(16),
          layerCol,
          layerCol,
          { speed: 1.05, density: 1.8, baseAlpha: 0.22, pulseAlpha: 0.58, startProgress: 1.0 },
        );
        trackMat(headToWo.material as THREE.ShaderMaterial);
        attnSub.add(headToWo);
      }
      this.attnHeadMeshes.push(headRow);

      // Exact filament from W_O Collector (-2.15, y, 0) -> Residual Core (0, y, 0)!
      const woToSpine = this.createFlowLine(
        [woPos, new THREE.Vector3(0, y, 0)],
        layerCol,
        layerCol,
        { speed: 1.15, density: 1.8, baseAlpha: 0.32, pulseAlpha: 0.72, startProgress: 1.0 },
      );
      trackMat(woToSpine.material as THREE.ShaderMaterial);
      attnSub.add(woToSpine);

      const attnTitle = trackLbl(
        this.createTextLabel(`Self-Attention · W_O`, 'txt-sub', () => {
          this.selectAndFocus(
            { kind: 'attention', layerIdx: l, label: `Слой ${l + 1} · Multi-Head Attention` },
            new THREE.Vector3(-4.2, y, 0),
          );
        }),
        0.78,
      );
      attnTitle.element.style.color = layerHex;
      attnTitle.position.set(-3.8, y + 0.62, 0);
      attnSub.add(attnTitle);

      // 2) Residual State Sphere (0, y, 0) + Logit Lens Label
      const resMat = trackMat(this.makeFresnelMaterial(layerCol, 1.15));
      const resNode = new THREE.Mesh(new THREE.SphereGeometry(0.23, 24, 24), resMat);
      resNode.position.set(0, y, 0);
      residualSub.add(resNode);
      this.registerClickable(
        resNode,
        {
          kind: 'logit_lens',
          layerIdx: l,
          label: `Слой ${l + 1} · Рентген токена (Logit Lens)`,
        },
        new THREE.Vector3(0, y, 0),
      );
      this.residualNodes.push(resNode);

      const fRing = new THREE.Mesh(
        new THREE.RingGeometry(0.42, 0.48, 36),
        new THREE.MeshBasicMaterial({
          color: 0xf43f5e,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0,
          blending: THREE.AdditiveBlending,
        }),
      );
      fRing.rotation.x = Math.PI / 2;
      fRing.position.set(0, y, 0);
      residualSub.add(fRing);
      this.faultRings.push(fRing);

      const lensTxt = trackLbl(
        this.createTextLabel('', 'txt-lens', () => {
          this.selectAndFocus(
            { kind: 'logit_lens', layerIdx: l, label: `Слой ${l + 1} · Рентген токена` },
            new THREE.Vector3(0, y, 0),
          );
        }),
        0.0,
      );
      lensTxt.position.set(0, y + 0.5, 0.25);
      residualSub.add(lensTxt);
      this.lensLabels.push(lensTxt);

      // 3) MoE Router Diamond (2.25, y, 0)
      const routerMat = trackMat(this.makeFresnelMaterial(layerCol, 1.15));
      const routerMesh = new THREE.Mesh(new THREE.OctahedronGeometry(0.26, 0), routerMat);
      routerMesh.position.set(2.25, y, 0);
      moeSub.add(routerMesh);
      this.registerClickable(
        routerMesh,
        { kind: 'router', layerIdx: l, label: `Слой ${l + 1} · Маршрутизатор MoE` },
        new THREE.Vector3(2.25, y, 0),
      );
      this.routerMeshes.push(routerMesh);

      const resToRouter = this.createFlowLine(
        [new THREE.Vector3(0, y, 0), new THREE.Vector3(2.25, y, 0)],
        layerCol,
        layerCol,
        { speed: 1.1, density: 1.8, baseAlpha: 0.3, pulseAlpha: 0.68, startProgress: 1.0 },
      );
      trackMat(resToRouter.material as THREE.ShaderMaterial);
      moeSub.add(resToRouter);

      // 4) Sparse MoE Experts (pure glowing Fresnel cores — wireframe cube appears only on click selection!)
      const coreRow: THREE.Mesh[] = [];
      const expLblRow: LabelObject[] = [];

      const boxGeo = new THREE.BoxGeometry(0.46, 0.62, 0.46);

      for (let e = 0; e < this.nExperts; e++) {
        const ez = -1.75 + (this.nExperts > 1 ? (e / (this.nExperts - 1)) * 3.5 : 0);
        const ex = 5.25;

        const core = new THREE.Mesh(
          new THREE.OctahedronGeometry(0.18, 1),
          trackMat(this.makeFresnelMaterial(layerCol, 0.45)),
        );
        core.position.set(ex, y, ez);
        moeSub.add(core);
        coreRow.push(core);

        const hitMesh = new THREE.Mesh(boxGeo, new THREE.MeshBasicMaterial({ visible: false }));
        hitMesh.position.set(ex, y, ez);
        moeSub.add(hitMesh);
        this.registerClickable(
          hitMesh,
          {
            kind: 'expert',
            layerIdx: l,
            expertIdx: e,
            label: `Слой ${l + 1} · Эксперт E${e + 1} (SwiGLU)`,
          },
          new THREE.Vector3(ex, y, ez),
          new THREE.Vector3(0.52, 0.62, 0.52),
        );

        const eLbl = trackLbl(
          this.createTextLabel(`E${e + 1}`, 'txt-expert', () => {
            this.selectAndFocus(
              {
                kind: 'expert',
                layerIdx: l,
                expertIdx: e,
                label: `Слой ${l + 1} · Эксперт E${e + 1} (SwiGLU)`,
              },
              new THREE.Vector3(ex, y, ez),
              new THREE.Vector3(0.52, 0.62, 0.52),
            );
          }),
          0.75,
        );
        eLbl.position.set(ex + 0.46, y + 0.05, ez);
        moeSub.add(eLbl);
        expLblRow.push(eLbl);
      }

      this.expertCoreMeshes.push(coreRow);
      this.expertLabels.push(expLblRow);
    }

    this.applyVisibility();
  }

  private clearGroupDeep(group: THREE.Group): void {
    group.traverse((obj) => {
      if (obj instanceof LabelObject && obj.element && obj.element.parentNode) {
        obj.element.parentNode.removeChild(obj.element);
      }
      this.clickableMap.delete(obj);
      if (obj instanceof THREE.Mesh || obj instanceof THREE.Line || obj instanceof THREE.Points) {
        obj.geometry.dispose();
        const m = obj.material;
        if (Array.isArray(m)) {
          m.forEach((item) => {
            if ('map' in item && item.map instanceof THREE.Texture) item.map.dispose();
            item.dispose();
          });
        } else if (m) {
          if ('map' in m && m.map instanceof THREE.Texture) m.map.dispose();
          const idx = this.shaderMaterials.indexOf(m as THREE.ShaderMaterial);
          if (idx >= 0) this.shaderMaterials.splice(idx, 1);
          const gIdx = this.growingFlowMats.findIndex((g) => g.mat === m);
          if (gIdx >= 0) this.growingFlowMats.splice(gIdx, 1);
          m.dispose();
        }
      }
    });
    group.clear();
  }

  private makeBarcodeTexture(barcode: number[], tint: THREE.Color): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 128;
    canvas.height = 24;
    const ctx = canvas.getContext('2d')!;
    ctx.clearRect(0, 0, 128, 24);

    const n = barcode.length || 16;
    const barW = 128 / n;
    for (let i = 0; i < n; i++) {
      const v = Math.max(-1, Math.min(1, barcode[i] ?? 0));
      const a = 0.22 + Math.abs(v) * 0.78;
      if (v >= 0) {
        ctx.fillStyle = `rgba(${Math.round(tint.r * 255)}, ${Math.round(tint.g * 255)}, ${Math.round(tint.b * 255)}, ${a})`;
      } else {
        ctx.fillStyle = `rgba(59, 130, 246, ${a * 0.85})`;
      }
      ctx.fillRect(i * barW + 1, 2, Math.max(1, barW - 2), 20);
    }
    const tex = new THREE.CanvasTexture(canvas);
    tex.needsUpdate = true;
    return tex;
  }

  private selectVisibleTokens(seq: TokenMeta[], sepPos: number | null): TokenMeta[] {
    const maxSlots = 18;
    if (seq.length <= maxSlots) return seq;
    // Always preserve key prompt tokens (up to 8) + recent generated tail so prompt never vanishes!
    const promptEnd = sepPos !== null ? Math.min(sepPos + 1, 8) : 6;
    const tailCount = maxSlots - promptEnd;
    return [...seq.slice(0, promptEnd), ...seq.slice(seq.length - tailCount)];
  }

  private syncTokenNodesFromTrace(tokTrace: TokenizationTrace): {
    streams: BezierStreamSpec[];
    lastX: number;
  } {
    const toks = tokTrace.tokens.slice(-20);
    const spacing = Math.min(0.98, 15.2 / Math.max(1, toks.length));
    const startX = -((toks.length - 1) * spacing) / 2 - 0.4;
    const promptOrigin = new THREE.Vector3(-0.4, -0.92, 2.72);
    const cryoA = new THREE.Color(0x2563eb);
    const cryoB = new THREE.Color(0x38bdf8);
    const streams: BezierStreamSpec[] = [];
    const visualTargets: TokenVisualTarget[] = [];

    toks.forEach((tok, idx) => {
      const tx = startX + idx * spacing;
      const tz = 2.05;
      const isSpecial = tok.kind === 'special';
      const tokCol = isSpecial ? new THREE.Color(0x64748b) : cryoB;
      const pillarH = isSpecial ? 0.08 : 0.24;

      visualTargets.push({
        key: `tok:${tok.pos}:${tok.id}`,
        pos: tok.pos,
        id: tok.id,
        display: formatTokenGlyph(tok.display.replace('▁', '␣')),
        subText: `#${tok.id}`,
        subClass: isSpecial ? 'txt-tok' : 'txt-tok active',
        x: tx,
        width: spacing,
        pillarH,
        color: tokCol,
        pillarOpacity: isSpecial ? 0.16 : 0.34,
        frameOpacity: isSpecial ? 0.35 : 0.82,
        showPin: !isSpecial,
        showFeeder: true,
        clickableMeta: {
          element: {
            kind: 'embedding',
            tokenPos: tok.pos,
            label: `Токен [${tok.pos}] «${tok.display}» (ID ${tok.id})`,
          },
          label: tok.display,
        },
      });

      if (!isSpecial) {
        const src = new THREE.Vector3(
          promptOrigin.x + (tx - promptOrigin.x) * 0.35,
          promptOrigin.y,
          promptOrigin.z,
        );
        const dst = new THREE.Vector3(tx, TOKEN_Y, tz);
        const ctrl = new THREE.Vector3((src.x + dst.x) * 0.5, -0.32, (src.z + dst.z) * 0.5);
        streams.push({
          key: `feeder:${idx}`,
          p0: src,
          p1: ctrl,
          p2: dst,
          colorA: cryoA,
          colorB: cryoB,
          count: 10,
          speed: 0.72,
          size: 1.28,
          spread: 0.022,
        });
      }
    });

    this.tokenRunway.syncTokens(visualTargets);
    const lastX = startX + Math.max(0, toks.length - 1) * spacing;
    this.lastActiveTokenPos.set(lastX, TOKEN_Y + 0.22, 2.05);
    return { streams, lastX };
  }

  private pushPrefillStreams(reachedLayers: number, waveIdx: number): void {
    const streams: BezierStreamSpec[] = [];
    const cryoA = new THREE.Color(0x2563eb);
    const cryoB = new THREE.Color(0x38bdf8);

    // Keep gentle prompt->token feeder flow
    for (let i = 0; i < Math.min(12, Math.max(1, this.tokenRunway.activeCount)); i++) {
      const tip = this.tokenRunway.getTipPosition(i);
      if (!tip) continue;
      const src = new THREE.Vector3(-0.4 + (tip.x + 0.4) * 0.35, -0.92, 2.72);
      streams.push({
        key: `feeder:${i}`,
        p0: src,
        p1: new THREE.Vector3((src.x + tip.x) * 0.5, -0.32, (src.z + tip.z) * 0.5),
        p2: new THREE.Vector3(tip.x, TOKEN_Y, tip.z),
        colorA: cryoA,
        colorB: cryoB,
        count: 8,
        speed: 0.78,
        size: 1.2,
        spread: 0.02,
      });
    }

    if (this.layerY.length > 0 && reachedLayers >= 0) {
      const entry = this.lastActiveTokenPos.clone();
      const spine0 = new THREE.Vector3(0, this.layerY[0], 0);
      streams.push({
        key: 'prefill:entry->L0',
        p0: entry,
        p1: new THREE.Vector3(entry.x * 0.4, (TOKEN_Y + this.layerY[0]) * 0.5, 1.1),
        p2: spine0,
        colorA: cryoB,
        colorB: getThermalColor(1 / (this.nLayers + 1)),
        count: 26,
        speed: 1.05,
        size: 1.55,
        spread: 0.045,
      });

      const maxEdge = Math.min(this.layerY.length - 1, reachedLayers);
      for (let l = 0; l < maxEdge; l++) {
        const pA = new THREE.Vector3(0, this.layerY[l], 0);
        const pB = new THREE.Vector3(0, this.layerY[l + 1], 0);
        const isWaveHere = this.prefillWaveActive && Math.abs(l - waveIdx) <= 1;
        streams.push({
          key: `prefill:spine:${l}`,
          p0: pA,
          p1: new THREE.Vector3(0, (pA.y + pB.y) * 0.5, 0.22),
          p2: pB,
          colorA: getThermalColor((l + 1) / (this.nLayers + 1)),
          colorB: getThermalColor((l + 2) / (this.nLayers + 1)),
          count: isWaveHere ? 32 : 18,
          speed: isWaveHere ? 1.25 : 0.92,
          size: isWaveHere ? 1.7 : 1.4,
          spread: 0.05,
        });
      }

      if (reachedLayers >= this.layerY.length) {
        const topY = this.layerY[this.layerY.length - 1];
        streams.push({
          key: 'prefill:top->lmhead',
          p0: new THREE.Vector3(0, topY, 0),
          p1: new THREE.Vector3(0, (topY + this.lmHeadPos.y) * 0.5, 0.12),
          p2: this.lmHeadPos.clone(),
          colorA: getThermalColor(this.nLayers / (this.nLayers + 1)),
          colorB: getThermalColor(0.98),
          count: 24,
          speed: 1.05,
          size: 1.55,
          spread: 0.04,
        });
      }

      // Subtle lateral attention/router shimmer on the active frontier layer
      const fl = Math.max(0, Math.min(this.nLayers - 1, this.prefillWaveActive ? waveIdx : reachedLayers));
      if (this.layerY[fl] !== undefined && this.attnHeadMeshes[fl]?.[0]) {
        const lCol = getThermalColor((fl + 1) / (this.nLayers + 1));
        const hMid = this.getHeadPosition(fl, Math.floor(this.nHeads / 2));
        const resPos = new THREE.Vector3(0, this.layerY[fl], 0);
        const routerPos = new THREE.Vector3(2.25, this.layerY[fl], 0);
        streams.push({
          key: `prefill:attn:${fl}`,
          p0: hMid,
          p1: new THREE.Vector3(-2.15, this.layerY[fl] + 0.1, hMid.z * 0.35),
          p2: resPos,
          colorA: cryoB,
          colorB: lCol,
          count: 14,
          speed: 0.95,
          size: 1.3,
          spread: 0.03,
        });
        streams.push({
          key: `prefill:moe:${fl}`,
          p0: resPos,
          p1: new THREE.Vector3(1.1, this.layerY[fl] + 0.08, 0),
          p2: routerPos,
          colorA: lCol,
          colorB: getThermalColor((fl + 2) / (this.nLayers + 1)),
          count: 14,
          speed: 0.95,
          size: 1.3,
          spread: 0.03,
        });
      }
    }

    this.buildBezierStreamParticles(streams, this.towerBuilt ? 'morph' : 'grow');
  }

  public renderLiveTokenPreview(tokTrace: TokenizationTrace, shootThroughTower = false): void {
    if (shootThroughTower) {
      this.beginPrefillPhase(tokTrace);
      return;
    }

    if (tokTrace.tokens.length === 0) {
      this.setIdleIfNoConversation();
      return;
    }

    if (!this.towerBuilt) {
      this.phase = 'tokenizing';
      if (!this.userHasMovedCamera) {
        this.frameCameraForCurrentState();
      }
    }

    if (this.phase === 'prefill') {
      this.syncTokenNodesFromTrace(tokTrace);
      const reached = this.towerBuilt ? this.nLayers : Math.max(0, this.prefillLastCascadeIdx);
      const wave = this.prefillWaveActive ? Math.max(0, this.prefillLastWaveBucket) : reached;
      this.pushPrefillStreams(reached, wave);
      return;
    }

    const { streams } = this.syncTokenNodesFromTrace(tokTrace);
    // While typing before submitting on a fresh session, show ONLY clean Prompt -> Tokens particles!
    this.buildBezierStreamParticles(streams, 'grow');
  }

  public renderStaticMemoryStack(
    turns: Array<{ prompt: string; fullAnswer: string }>,
    enabled: boolean,
  ): void {
    this.clearGroupDeep(this.memoryGroup);
    if (turns.length === 0) return;

    const memX = -8.35;
    const memZ = 0.85;
    const vis = turns.slice(-6);
    const offsetIdx = Math.max(0, turns.length - vis.length);

    const plinthMat = this.makeFrostedShelfMaterial(
      new THREE.Color(enabled ? 0x10b981 : 0x475569),
    );
    const plinth = new THREE.Mesh(new THREE.PlaneGeometry(2.75, 1.35), plinthMat);
    plinth.rotation.x = -Math.PI / 2;
    plinth.position.set(memX, 2.05, memZ);
    this.memoryGroup.add(plinth);

    const topY = 2.95 + (vis.length - 1) * 1.85;
    this.memoryGroup.add(
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(memX, 2.05, memZ),
          new THREE.Vector3(memX, topY + 0.55, memZ),
        ]),
        new THREE.LineBasicMaterial({
          color: enabled ? 0x10b981 : 0x475569,
          transparent: true,
          opacity: enabled ? 0.45 : 0.2,
        }),
      ),
    );

    const hdr = this.createTextLabel(
      enabled
        ? `ПАМЯТЬ KV-CACHE · ${turns.length} ХОД.`
        : 'ПАМЯТЬ ОТКЛЮЧЕНА (АМНЕЗИЯ)',
      'txt-layer',
      () => {
        this.selectAndFocus(
          { kind: 'memory', label: 'Память диалога и KV-Cache' },
          new THREE.Vector3(memX, (2.95 + topY) * 0.5, memZ),
        );
      },
    );
    hdr.element.style.color = enabled ? '#6ee7b7' : '#64748b';
    hdr.position.set(memX, topY + 0.95, memZ);
    this.memoryGroup.add(hdr);

    vis.forEach((t, i) => {
      const realIdx = offsetIdx + i;
      const cy = 2.95 + i * 1.85;
      const col = new THREE.Color(enabled ? 0x10b981 : 0x475569);

      const wire = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(2.15, 0.52, 0.7)),
        new THREE.LineBasicMaterial({
          color: col,
          transparent: true,
          opacity: enabled ? 0.68 : 0.22,
        }),
      );
      wire.position.set(memX, cy, memZ);
      this.memoryGroup.add(wire);

      const kBar = new THREE.Mesh(
        new THREE.BoxGeometry(0.82, 0.22, 0.36),
        new THREE.MeshBasicMaterial({
          color: enabled ? 0x38bdf8 : 0x334155,
          transparent: true,
          opacity: enabled ? 0.35 : 0.12,
        }),
      );
      kBar.position.set(memX - 0.48, cy, memZ);
      this.memoryGroup.add(kBar);

      const vBar = new THREE.Mesh(
        new THREE.BoxGeometry(0.82, 0.22, 0.36),
        new THREE.MeshBasicMaterial({
          color: enabled ? 0x10b981 : 0x334155,
          transparent: true,
          opacity: enabled ? 0.35 : 0.12,
        }),
      );
      vBar.position.set(memX + 0.48, cy, memZ);
      this.memoryGroup.add(vBar);

      const hit = new THREE.Mesh(
        new THREE.BoxGeometry(2.35, 0.72, 0.9),
        new THREE.MeshBasicMaterial({ visible: false }),
      );
      hit.position.set(memX, cy, memZ);
      this.memoryGroup.add(hit);
      const focusP = new THREE.Vector3(memX, cy, memZ);
      this.registerClickable(
        hit,
        {
          kind: 'memory',
          memoryTurnIdx: realIdx,
          label: `Память KV-Cache · Ход #${realIdx + 1}`,
        },
        focusP,
      );

      const shortP = (t.prompt.length > 18 ? t.prompt.slice(0, 18) + '…' : t.prompt)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
      const lbl = this.createHtmlLabel(
        `<div class="txt-tok-wrap">
          <span class="txt-tok" style="color:${enabled ? '#6ee7b7' : '#64748b'};">Ход #${realIdx + 1} · «${shortP}»</span>
          <span class="txt-tok-weight" style="color:${enabled ? '#38bdf8' : '#475569'};">K/V буфер готов</span>
        </div>`,
        '',
        () => {
          this.selectAndFocus(
            {
              kind: 'memory',
              memoryTurnIdx: realIdx,
              label: `Память KV-Cache · Ход #${realIdx + 1}`,
            },
            focusP,
          );
        },
      );
      lbl.position.set(memX, cy - 0.44, memZ + 0.36);
      this.memoryGroup.add(lbl);
    });
  }

  private renderActiveMemoryBank(
    mem: StepMemoryInfo | undefined,
    streams: BezierStreamSpec[],
    disabledHistoryTurns?: Array<{ prompt: string; fullAnswer: string }>,
  ): void {
    this.clearGroupDeep(this.memoryGroup);
    const memLineSpecs: FlowLineSpec[] = [];
    if (!mem || mem.turns_count === 0) {
      this.memoryFlowLines.syncLines([], this.clock.getElapsedTime());
      if (disabledHistoryTurns && disabledHistoryTurns.length > 0) {
        this.renderStaticMemoryStack(disabledHistoryTurns, false);
      }
      return;
    }

    const memX = -8.35;
    const memZ = 0.85;
    const vis = mem.turns.slice(-6);
    const emerald = new THREE.Color(0x10b981);
    const cyan = new THREE.Color(0x38bdf8);

    const plinthMat = this.makeFrostedShelfMaterial(emerald);
    plinthMat.uniforms.uActiveBoost.value = 0.45 + Math.min(0.6, mem.total_recall_share * 1.4);
    const plinth = new THREE.Mesh(new THREE.PlaneGeometry(2.85, 1.38), plinthMat);
    plinth.rotation.x = -Math.PI / 2;
    plinth.position.set(memX, 2.05, memZ);
    this.memoryGroup.add(plinth);

    const topY = 2.95 + (vis.length - 1) * 1.85;
    this.memoryGroup.add(
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(memX, 2.05, memZ),
          new THREE.Vector3(memX, topY + 0.55, memZ),
        ]),
        new THREE.LineBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.55 }),
      ),
    );

    const hdr = this.createTextLabel(
      `ПАМЯТЬ KV-CACHE · ${mem.memory_kv_mb.toFixed(1)} МБ (${mem.memory_tokens} ТОК)`,
      'txt-layer',
      () => {
        this.selectAndFocus(
          { kind: 'memory', label: 'Память диалога и KV-Cache' },
          new THREE.Vector3(memX, (2.95 + topY) * 0.5, memZ),
        );
      },
    );
    hdr.element.style.color = '#6ee7b7';
    hdr.position.set(memX, topY + 0.98, memZ);
    this.memoryGroup.add(hdr);

    vis.forEach((turn, idx) => {
      const cy = 2.95 + idx * 1.85;
      const recall = turn.mean_attention;
      const isStrong = recall >= 0.04;
      const wireCol = isStrong ? new THREE.Color(0x34d399) : new THREE.Color(0x0d9488);

      const wire = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(2.15, 0.54, 0.72)),
        new THREE.LineBasicMaterial({
          color: wireCol,
          transparent: true,
          opacity: 0.45 + Math.min(0.55, recall * 1.8),
        }),
      );
      wire.position.set(memX, cy, memZ);
      this.memoryGroup.add(wire);

      // Dual inner K (Key) and V (Value) glowing tensor blocks!
      const kBar = new THREE.Mesh(
        new THREE.BoxGeometry(0.84, 0.24 + recall * 0.16, 0.38),
        new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          transparent: true,
          opacity: 0.26 + Math.min(0.65, recall * 1.6),
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        }),
      );
      kBar.position.set(memX - 0.48, cy, memZ);
      this.memoryGroup.add(kBar);

      const vBar = new THREE.Mesh(
        new THREE.BoxGeometry(0.84, 0.24 + recall * 0.16, 0.38),
        new THREE.MeshBasicMaterial({
          color: 0x10b981,
          transparent: true,
          opacity: 0.26 + Math.min(0.65, recall * 1.6),
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        }),
      );
      vBar.position.set(memX + 0.48, cy, memZ);
      this.memoryGroup.add(vBar);

      const focusP = new THREE.Vector3(memX, cy, memZ);
      const hit = new THREE.Mesh(
        new THREE.BoxGeometry(2.35, 0.75, 0.9),
        new THREE.MeshBasicMaterial({ visible: false }),
      );
      hit.position.copy(focusP);
      this.memoryGroup.add(hit);
      this.registerClickable(
        hit,
        {
          kind: 'memory',
          memoryTurnIdx: turn.turn_index,
          label: `Память KV-Cache · Ход #${turn.turn_index + 1}`,
        },
        focusP,
        new THREE.Vector3(2.3, 0.68, 0.86),
      );

      const shortP = (
        turn.prompt_preview.length > 18
          ? turn.prompt_preview.slice(0, 18) + '…'
          : turn.prompt_preview
      )
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
      const topRecTok = turn.top_attended_tokens[0]?.display;
      const safeRec = topRecTok
        ? formatTokenGlyph(topRecTok)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
        : '';

      const lbl = this.createHtmlLabel(
        `<div class="txt-tok-wrap">
          <span class="txt-tok" style="color:${isStrong ? '#a7f3d0' : '#6ee7b7'};font-weight:${isStrong ? '700' : '500'};">Ход #${turn.turn_index + 1} · «${shortP}»</span>
          <span class="txt-tok-weight" style="color:#34d399;">Внимание ${Math.round(recall * 100)}% · ${turn.kv_kb.toFixed(0)} КБ${safeRec && recall >= 0.02 ? ` · ↳ «${safeRec}»` : ''}</span>
        </div>`,
        '',
        () => {
          this.selectAndFocus(
            {
              kind: 'memory',
              memoryTurnIdx: turn.turn_index,
              label: `Память KV-Cache · Ход #${turn.turn_index + 1}`,
            },
            focusP,
          );
        },
      );
      lbl.position.set(memX, cy - 0.46, memZ + 0.38);
      this.memoryGroup.add(lbl);

      // Shoot genuine Attention Recall Beams from this KV-Cache Capsule into each Layer's Attention Heads!
      const emitPort = new THREE.Vector3(memX + 1.08, cy, memZ);
      turn.layer_attention.forEach((wLayer, lIdx) => {
        if (lIdx >= this.nLayers || wLayer < 0.02) return;
        const targetHead = this.getHeadPosition(lIdx, 0);
        const ctrl = new THREE.Vector3(
          (emitPort.x + targetHead.x) * 0.5,
          (emitPort.y + targetHead.y) * 0.5 + 0.22,
          (emitPort.z + targetHead.z) * 0.5 + 0.35,
        );
        memLineSpecs.push({
          key: `mem:${turn.turn_index}:${lIdx}`,
          p0: emitPort,
          p1: ctrl,
          p2: targetHead,
          colorA: emerald,
          colorB: cyan,
          speed: 1.05 + wLayer * 1.1,
          density: 2.2,
          baseAlpha: Math.min(0.45, 0.1 + wLayer * 0.7),
          pulseAlpha: Math.min(0.95, 0.35 + wLayer * 1.5),
        });
        if (this.vis.memory) {
          streams.push({
            key: `mem:${turn.turn_index}:${lIdx}`,
            group: 'mem',
            p0: emitPort,
            p1: ctrl,
            p2: targetHead,
            colorA: emerald,
            colorB: cyan,
            count: Math.min(42, Math.round(8 + wLayer * 55)),
            speed: 0.75 + wLayer * 0.65,
            size: 1.45,
            spread: 0.035,
          });
        }
      });
    });
    this.memoryFlowLines.syncLines(memLineSpecs, this.clock.getElapsedTime());
  }

  private makeCausalMatrixTexture(
    size: number,
    rows: number[][],
    sinkCol: number[],
  ): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 256;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = '#050914';
    ctx.fillRect(0, 0, 256, 256);

    const pad = 10;
    const sinkW = 18;
    const gap = 6;
    const matX = pad + sinkW + gap;
    const matSize = 256 - matX - pad;
    const n = Math.max(1, size);
    const cell = matSize / n;

    // Leftmost Attention Sink column (amber-violet)
    for (let r = 0; r < n; r++) {
      const sVal = Math.max(0, Math.min(1, sinkCol[r] ?? 0));
      const intensity = Math.pow(sVal, 0.7);
      ctx.fillStyle = `rgba(245, 158, 11, ${0.18 + intensity * 0.82})`;
      ctx.fillRect(pad, pad + r * cell + 1, sinkW - 2, Math.max(2, cell - 2));
    }

    // Lower-triangular causal attention cells + Upper-triangular MASK -inf hatch
    for (let r = 0; r < n; r++) {
      const row = rows[r] || [];
      for (let c = 0; c < n; c++) {
        const cx = matX + c * cell;
        const cy = pad + r * cell;
        if (c > r) {
          // Strictly masked future token (MASK -∞)
          ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
          ctx.fillRect(cx + 1, cy + 1, Math.max(2, cell - 2), Math.max(2, cell - 2));
          ctx.strokeStyle = 'rgba(244, 63, 94, 0.22)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(cx + 2, cy + cell - 2);
          ctx.lineTo(cx + cell - 2, cy + 2);
          ctx.stroke();
        } else {
          const w = Math.max(0, Math.min(1, row[c] ?? 0));
          const boosted = Math.min(1, Math.pow(w * 2.4, 0.62));
          const col = getThermalColor(boosted);
          ctx.fillStyle = `rgba(${Math.round(col.r * 255)}, ${Math.round(col.g * 255)}, ${Math.round(col.b * 255)}, ${0.14 + boosted * 0.86})`;
          ctx.fillRect(cx + 1, cy + 1, Math.max(2, cell - 2), Math.max(2, cell - 2));
        }
      }
    }

    // Crisp diagonal causal frontier line
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.75)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(matX, pad);
    ctx.lineTo(matX + matSize, pad + matSize);
    ctx.stroke();

    // Subtle "MASK -∞" stamp in upper-right masked triangle
    ctx.fillStyle = 'rgba(251, 113, 133, 0.65)';
    ctx.font = 'bold 14px monospace';
    ctx.textAlign = 'right';
    ctx.fillText('MASK −∞', matX + matSize - 6, pad + 20);

    const tex = new THREE.CanvasTexture(canvas);
    tex.needsUpdate = true;
    return tex;
  }

  private makeExpertAtlasTexture(
    nTotal: number,
    top8Ids: number[],
    expertHits: Record<string, number>,
    layerCol: THREE.Color,
  ): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 128;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = '#050a16';
    ctx.fillRect(0, 0, 256, 128);

    const cols = nTotal >= 100 ? 16 : 8;
    const rows = Math.max(1, Math.ceil(nTotal / cols));
    const pad = 6;
    const cw = (256 - pad * 2) / cols;
    const ch = (128 - pad * 2) / rows;

    const topSet = new Set(top8Ids);
    const top2Set = new Set(top8Ids.slice(0, 2));
    let maxHit = 1;
    for (const v of Object.values(expertHits)) {
      if (v > maxHit) maxHit = v;
    }

    for (let eid = 0; eid < nTotal; eid++) {
      const r = Math.floor(eid / cols);
      const c = eid % cols;
      const x = pad + c * cw + 1.2;
      const y = pad + r * ch + 1.2;
      const w = Math.max(2, cw - 2.4);
      const h = Math.max(2, ch - 2.4);

      if (top2Set.has(eid)) {
        ctx.fillStyle = '#fef08a';
        ctx.fillRect(x, y, w, h);
      } else if (topSet.has(eid)) {
        ctx.fillStyle = '#f97316';
        ctx.fillRect(x, y, w, h);
      } else {
        const hits = expertHits[String(eid)] ?? 0;
        if (hits > 0) {
          const frac = Math.min(1, hits / maxHit);
          ctx.fillStyle = `rgba(${Math.round(layerCol.r * 255)}, ${Math.round(layerCol.g * 255)}, ${Math.round(layerCol.b * 255)}, ${0.22 + frac * 0.58})`;
          ctx.fillRect(x, y, w, h);
        } else {
          ctx.fillStyle = 'rgba(30, 41, 59, 0.55)';
          ctx.fillRect(x, y, w, h);
        }
      }
    }

    const tex = new THREE.CanvasTexture(canvas);
    tex.needsUpdate = true;
    return tex;
  }

  public renderStaticRagPillar(ragText: string): void {
    this.clearGroupDeep(this.ragGroup);
    this.clearGroupDeep(this.ragLinesGroup);
    const clean = ragText.trim();
    if (!clean) return;

    const ragX = 9.85;
    const ragZ = 1.65;
    const violet = new THREE.Color(0xa855f7);

    const plinthMat = this.makeFrostedShelfMaterial(violet);
    const plinth = new THREE.Mesh(new THREE.PlaneGeometry(2.6, 1.35), plinthMat);
    plinth.rotation.x = -Math.PI / 2;
    plinth.position.set(ragX, 2.05, ragZ);
    this.ragGroup.add(plinth);

    const wire = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(2.1, 3.6, 0.72)),
      new THREE.LineBasicMaterial({ color: violet, transparent: true, opacity: 0.58 }),
    );
    wire.position.set(ragX, 4.1, ragZ);
    this.ragGroup.add(wire);

    for (let s = 0; s < 5; s++) {
      const slice = new THREE.Mesh(
        new THREE.BoxGeometry(1.72, 0.16, 0.42),
        new THREE.MeshBasicMaterial({
          color: s % 2 === 0 ? 0xa855f7 : 0xf59e0b,
          transparent: true,
          opacity: 0.28,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        }),
      );
      slice.position.set(ragX, 2.9 + s * 0.6, ragZ);
      this.ragGroup.add(slice);
    }

    const focusP = new THREE.Vector3(ragX, 4.1, ragZ);
    const hit = new THREE.Mesh(
      new THREE.BoxGeometry(2.4, 4.0, 1.0),
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    hit.position.copy(focusP);
    this.ragGroup.add(hit);
    this.registerClickable(
      hit,
      { kind: 'rag', label: 'Внешний документ RAG (Grounding)' },
      focusP,
      new THREE.Vector3(2.35, 3.8, 0.92),
    );

    const prev = (clean.length > 26 ? clean.slice(0, 26) + '…' : clean)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
    const lbl = this.createHtmlLabel(
      `<div class="txt-tok-wrap">
        <span class="txt-tok" style="color:#d8b4fe;font-weight:700;">RAG ДОКУМЕНТ · ГОТОВ</span>
        <span class="txt-tok-weight" style="color:#fbbf24;">«${prev}»</span>
      </div>`,
      '',
      () => this.selectAndFocus({ kind: 'rag', label: 'Внешний документ RAG (Grounding)' }, focusP),
    );
    lbl.position.set(ragX, 6.25, ragZ);
    this.ragGroup.add(lbl);
  }

  private renderActiveRagPillar(
    rag: RagTrace | null | undefined,
    streams: BezierStreamSpec[],
    staticRagText?: string,
  ): void {
    this.clearGroupDeep(this.ragGroup);
    this.clearGroupDeep(this.ragLinesGroup);
    const ragLineSpecs: FlowLineSpec[] = [];
    if (!rag || !rag.active) {
      this.ragFlowLines.syncLines([], this.clock.getElapsedTime());
      if (staticRagText && staticRagText.trim()) {
        this.renderStaticRagPillar(staticRagText);
      }
      return;
    }

    const ragX = 9.85;
    const ragZ = 1.65;
    const violet = new THREE.Color(0xa855f7);
    const gold = new THREE.Color(0xfbbf24);
    const strength = Math.min(1, rag.mean_attention * 2.2);

    const plinthMat = this.makeFrostedShelfMaterial(violet);
    plinthMat.uniforms.uActiveBoost.value = 0.55 + strength * 0.6;
    const plinth = new THREE.Mesh(new THREE.PlaneGeometry(2.7, 1.4), plinthMat);
    plinth.rotation.x = -Math.PI / 2;
    plinth.position.set(ragX, 2.05, ragZ);
    this.ragGroup.add(plinth);

    const pillarH = 4.4;
    const pillarCenterY = 4.55;
    const wire = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(2.15, pillarH, 0.76)),
      new THREE.LineBasicMaterial({
        color: strength > 0.25 ? gold : violet,
        transparent: true,
        opacity: 0.45 + strength * 0.5,
      }),
    );
    wire.position.set(ragX, pillarCenterY, ragZ);
    this.ragGroup.add(wire);

    for (let s = 0; s < 6; s++) {
      const lW = rag.layer_attention[s] ?? 0;
      const slice = new THREE.Mesh(
        new THREE.BoxGeometry(1.75, 0.2 + lW * 0.28, 0.44),
        new THREE.MeshBasicMaterial({
          color: lW > 0.15 ? 0xfbbf24 : 0xa855f7,
          transparent: true,
          opacity: 0.22 + Math.min(0.65, lW * 1.6),
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        }),
      );
      slice.position.set(ragX, 2.75 + s * 0.72, ragZ);
      this.ragGroup.add(slice);
    }

    const focusP = new THREE.Vector3(ragX, pillarCenterY, ragZ);
    const hit = new THREE.Mesh(
      new THREE.BoxGeometry(2.4, pillarH + 0.4, 1.0),
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    hit.position.copy(focusP);
    this.ragGroup.add(hit);
    this.registerClickable(
      hit,
      { kind: 'rag', label: 'Внешний документ RAG (Grounding)' },
      focusP,
      new THREE.Vector3(2.35, 3.8, 0.92),
    );

    const topWord = rag.top_attended_tokens[0]?.display;
    const safeTop = topWord
      ? formatTokenGlyph(topWord).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      : '';
    const hdr = this.createHtmlLabel(
      `<div class="txt-tok-wrap">
        <span class="txt-tok" style="color:#e9d5ff;font-weight:700;">RAG · ${Math.round(rag.mean_attention * 100)}% (${rag.tokens} ТОК)</span>
        <span class="txt-tok-weight" style="color:#fbbf24;">${safeTop ? `↳ «${safeTop}»` : 'Заземление контекста'}</span>
      </div>`,
      '',
      () => this.selectAndFocus({ kind: 'rag', label: 'Внешний документ RAG (Grounding)' }, focusP),
    );
    hdr.position.set(ragX, pillarCenterY + pillarH / 2 + 0.58, ragZ);
    this.ragGroup.add(hdr);

    // Shoot real violet-gold Grounding Beams from RAG Pillar into each layer's Attention W_O collector!
    rag.layer_attention.forEach((wL, lIdx) => {
      if (lIdx >= this.nLayers || wL < 0.025) return;
      const emitP = new THREE.Vector3(ragX - 1.05, 2.75 + lIdx * 0.72, ragZ);
      const dstP = new THREE.Vector3(-2.15, this.layerY[lIdx], 0.15);
      const ctrl = new THREE.Vector3(3.2, (emitP.y + dstP.y) * 0.5 + 0.75, 2.85);
      ragLineSpecs.push({
        key: `rag:${lIdx}`,
        p0: emitP,
        p1: ctrl,
        p2: dstP,
        colorA: violet,
        colorB: gold,
        speed: 0.95 + wL * 1.1,
        density: 2.2,
        baseAlpha: Math.min(0.42, 0.08 + wL * 0.65),
        pulseAlpha: Math.min(0.92, 0.3 + wL * 1.4),
      });
      if (this.vis.rag) {
        streams.push({
          key: `rag:${lIdx}`,
          group: 'rag',
          p0: emitP,
          p1: ctrl,
          p2: dstP,
          colorA: violet,
          colorB: gold,
          count: Math.min(36, Math.round(6 + wL * 48)),
          speed: 0.72 + wL * 0.55,
          size: 1.45,
          spread: 0.04,
        });
      }
    });
    this.ragFlowLines.syncLines(ragLineSpecs, this.clock.getElapsedTime());
  }

  private renderRoPEDials(visTokens: TokenMeta[], spacing: number, startX: number): void {
    this.clearGroupDeep(this.ropeGroup);
    if (visTokens.length === 0) return;

    const ringGeo = new THREE.RingGeometry(0.14, 0.175, 24);
    const tz = 2.05;
    const dialY = TOKEN_Y - 0.105;

    visTokens.forEach((tok, idx) => {
      const tx = startX + idx * spacing;
      const thFast = tok.rope_fast ?? (tok.raw_pos ?? tok.pos) * 1.0;
      const thMid = tok.rope_mid ?? (tok.raw_pos ?? tok.pos) * 0.08;

      const ring = new THREE.Mesh(
        ringGeo,
        new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.42,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        }),
      );
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(tx, dialY, tz);
      this.ropeGroup.add(ring);

      // Fast frequency phase needle (cyan)
      const fastPts = [
        new THREE.Vector3(tx, dialY + 0.005, tz),
        new THREE.Vector3(tx + Math.cos(thFast) * 0.19, dialY + 0.005, tz + Math.sin(thFast) * 0.19),
      ];
      this.ropeGroup.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(fastPts),
          new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.92 }),
        ),
      );

      // Mid frequency phase needle (violet)
      const midPts = [
        new THREE.Vector3(tx, dialY + 0.008, tz),
        new THREE.Vector3(tx + Math.cos(thMid) * 0.13, dialY + 0.008, tz + Math.sin(thMid) * 0.13),
      ];
      this.ropeGroup.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(midPts),
          new THREE.LineBasicMaterial({ color: 0xa78bfa, transparent: true, opacity: 0.85 }),
        ),
      );
    });

    const rightX = startX + Math.max(0, visTokens.length - 1) * spacing + 1.05;
    const ropeTagPos = new THREE.Vector3(rightX, dialY + 0.08, tz);
    const ropeLbl = this.createTextLabel('⟳ RoPE θ=10⁷', 'txt-sub', () => {
      this.selectAndFocus(
        { kind: 'rope', label: 'RoPE · Вращающиеся позиционные эмбеддинги' },
        ropeTagPos,
      );
    });
    ropeLbl.element.style.color = '#7dd3fc';
    ropeLbl.position.copy(ropeTagPos);
    this.ropeGroup.add(ropeLbl);
  }

  private renderGqaAndQkNorm(step: TokenStepTrace, focusLayer: number): void {
    this.clearGroupDeep(this.gqaGroup);
    const kvGeo = new THREE.OctahedronGeometry(0.13, 0);

    for (let l = 0; l < this.nLayers; l++) {
      const gqa = step.layers[l]?.attention?.gqa;
      if (!gqa) continue;
      const y = this.layerY[l];
      const nKv = Math.min(4, Math.max(1, gqa.n_kv_heads));
      const isFocus = l === focusLayer;
      const kvX = -6.78;

      for (let k = 0; k < nKv; k++) {
        const kz = nKv > 1 ? -1.35 + (k / (nKv - 1)) * 2.7 : 0;
        const w = gqa.kv_group_weights[k] ?? 0.25;
        const col = new THREE.Color(isFocus ? 0x2dd4bf : 0x0d9488);
        const kvPos = new THREE.Vector3(kvX, y, kz);

        const kvMesh = new THREE.Mesh(kvGeo, this.makeFresnelMaterial(col, isFocus ? 0.9 + w * 1.4 : 0.45));
        kvMesh.position.copy(kvPos);
        kvMesh.scale.setScalar(0.85 + w * 0.75);
        this.gqaGroup.add(kvMesh);

        // QK-Norm stabilization halo ring around KV crystal
        const qkRing = new THREE.Mesh(
          new THREE.RingGeometry(0.18, 0.21, 20),
          new THREE.MeshBasicMaterial({
            color: gqa.k_rms_pre > 4.0 ? 0xf59e0b : 0x38bdf8,
            side: THREE.DoubleSide,
            transparent: true,
            opacity: isFocus ? 0.62 : 0.22,
            blending: THREE.AdditiveBlending,
            depthWrite: false,
          }),
        );
        qkRing.rotation.x = -Math.PI / 2;
        qkRing.position.set(kvX, y - 0.14, kz);
        this.gqaGroup.add(qkRing);

        // Grouping filaments linking shared KV crystal -> its Q-head cluster!
        const headsPerKv = Math.max(1, Math.ceil(this.nHeads / nKv));
        const hStart = Math.min(this.nHeads - 1, Math.floor((k * this.nHeads) / nKv));
        const hEnd = Math.min(this.nHeads, hStart + headsPerKv);
        for (let h = hStart; h < hEnd; h++) {
          const hPos = this.getHeadPosition(l, h);
          const mid = new THREE.Vector3((kvPos.x + hPos.x) * 0.5, y + 0.08, (kvPos.z + hPos.z) * 0.5);
          this.gqaGroup.add(
            new THREE.Line(
              new THREE.BufferGeometry().setFromPoints(
                new THREE.QuadraticBezierCurve3(kvPos, mid, hPos).getPoints(10),
              ),
              new THREE.LineBasicMaterial({
                color: 0x2dd4bf,
                transparent: true,
                opacity: isFocus ? 0.42 : 0.14,
              }),
            ),
          );
        }

        if (isFocus) {
          this.registerClickable(
            kvMesh,
            { kind: 'gqa', layerIdx: l, label: `Слой ${l + 1} · GQA (${gqa.n_q_heads}Q→${gqa.n_kv_heads}KV) и QK-Norm` },
            kvPos,
          );
        }
      }

      if (isFocus) {
        const gqaPos = new THREE.Vector3(kvX, y + 0.56, 0);
        const gqaLbl = this.createTextLabel(
          `GQA ${gqa.n_q_heads}Q→${gqa.n_kv_heads}KV · QK ${gqa.q_rms_pre.toFixed(1)}→${gqa.q_rms_post.toFixed(1)}`,
          'txt-sub',
          () => {
            this.selectAndFocus(
              { kind: 'gqa', layerIdx: l, label: `Слой ${l + 1} · GQA и QK-Norm` },
              gqaPos,
            );
          },
        );
        gqaLbl.element.style.color = '#5eead4';
        gqaLbl.position.copy(gqaPos);
        this.gqaGroup.add(gqaLbl);
      }
    }
  }

  private renderCausalMatrixAndSinks(
    step: TokenStepTrace,
    focusLayer: number,
    streams: BezierStreamSpec[],
    dynLineSpecs?: FlowLineSpec[],
  ): void {
    this.clearGroupDeep(this.attnMatrixGroup);
    const sink = step.attn_sink;
    const cm = step.causal_matrix;

    // 1) Attention Sink Beacon on front-left of Token Runway
    if (sink) {
      const sinkPos = new THREE.Vector3(-8.35, 0.36, 2.35);
      const amber = new THREE.Color(0xf59e0b);
      const beacon = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.24, 0),
        this.makeFresnelMaterial(amber, 1.0 + sink.mean_sink_share),
      );
      beacon.position.copy(sinkPos);
      this.attnMatrixGroup.add(beacon);

      const sinkRing = new THREE.Mesh(
        new THREE.RingGeometry(0.32, 0.38, 28),
        new THREE.MeshBasicMaterial({
          color: 0xf59e0b,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.48,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        }),
      );
      sinkRing.rotation.x = -Math.PI / 2;
      sinkRing.position.set(sinkPos.x, 0.14, sinkPos.z);
      this.attnMatrixGroup.add(sinkRing);

      this.registerClickable(
        beacon,
        { kind: 'attn_matrix', label: 'Causal Mask и Attention Sinks' },
        sinkPos,
      );

      const sLbl = this.createHtmlLabel(
        `<div class="txt-tok-wrap">
          <span class="txt-tok" style="color:#fbbf24;font-weight:700;">⚓ SINK · ${Math.round(sink.mean_sink_share * 100)}%</span>
          <span class="txt-tok-weight" style="color:#fcd34d;">&lt;|im_start|&gt; якорь</span>
        </div>`,
        '',
        () =>
          this.selectAndFocus(
            { kind: 'attn_matrix', label: 'Causal Mask и Attention Sinks' },
            sinkPos,
          ),
      );
      sLbl.position.set(sinkPos.x, sinkPos.y - 0.42, sinkPos.z + 0.32);
      this.attnMatrixGroup.add(sLbl);

      // Luminous arc showing sink stabilization feeding focus layer Attention H1
      if (this.attnHeadMeshes[focusLayer]?.[0]) {
        const h0 = this.attnHeadMeshes[focusLayer][0].position.clone();
        const ctrl = new THREE.Vector3(-7.4, (sinkPos.y + h0.y) * 0.5, 1.85);
        if (dynLineSpecs && this.vis.attnMatrix) {
          dynLineSpecs.push({
            key: 'sink:beam',
            p0: sinkPos,
            p1: ctrl,
            p2: h0,
            colorA: amber,
            colorB: new THREE.Color(0xa855f7),
            speed: 0.9,
            density: 2.0,
            baseAlpha: 0.14 + sink.mean_sink_share * 0.25,
            pulseAlpha: 0.55,
          });
        }
        if (this.vis.attnMatrix) {
          streams.push({
            key: 'sink:beam',
            group: 'sink',
            p0: sinkPos,
            p1: ctrl,
            p2: h0,
            colorA: amber,
            colorB: new THREE.Color(0xa855f7),
            count: Math.max(6, Math.round(sink.mean_sink_share * 22)),
            speed: 0.65,
            size: 1.25,
            spread: 0.03,
          });
        }
      }
    }

    // 2) Tilted 3D Causal Attention Matrix Panel on front-right of floor
    if (cm && cm.size > 0) {
      const matPos = new THREE.Vector3(8.85, 0.92, 3.15);
      const tex = this.makeCausalMatrixTexture(cm.size, cm.rows, cm.sink_col);
      const panelGeo = new THREE.PlaneGeometry(2.6, 2.6);
      const panel = new THREE.Mesh(
        panelGeo,
        new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0.92, side: THREE.DoubleSide }),
      );
      panel.position.copy(matPos);
      panel.rotation.set(-0.24, -0.34, 0);
      this.attnMatrixGroup.add(panel);

      const frame = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(2.64, 2.64, 0.04)),
        new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.65 }),
      );
      frame.position.copy(matPos);
      frame.rotation.copy(panel.rotation);
      this.attnMatrixGroup.add(frame);

      this.registerClickable(
        panel,
        { kind: 'attn_matrix', label: `Causal Attention Mask (${cm.size}×${cm.size})` },
        matPos,
        new THREE.Vector3(2.8, 2.8, 0.16),
        panel.rotation,
      );

      const mLbl = this.createTextLabel(`CAUSAL MASK (${cm.size}×${cm.size})`, 'txt-sub', () => {
        this.selectAndFocus(
          { kind: 'attn_matrix', label: `Causal Attention Mask (${cm.size}×${cm.size})` },
          matPos,
          new THREE.Vector3(2.8, 2.8, 0.16),
          panel.rotation,
        );
      });
      mLbl.element.style.color = '#7dd3fc';
      mLbl.position.set(matPos.x, matPos.y + 1.56, matPos.z);
      this.attnMatrixGroup.add(mLbl);
    }
  }

  private renderExpertAtlasWings(step: TokenStepTrace, focusLayer: number): void {
    this.clearGroupDeep(this.expertAtlasGroup);
    const wingGeo = new THREE.PlaneGeometry(2.05, 1.06);
    const wingBox = new THREE.EdgesGeometry(new THREE.BoxGeometry(2.08, 1.09, 0.04));

    for (let l = 0; l < this.nLayers; l++) {
      const moe = step.layers[l]?.moe;
      if (!moe || !moe.top8_expert_ids) continue;
      const y = this.layerY[l];
      const lCol = getThermalColor((l + 1) / (this.nLayers + 1));
      const isFocus = l === focusLayer;
      const pos = new THREE.Vector3(7.35, y, 0);

      const nTot = moe.n_total_experts ?? 128;
      const tex = this.makeExpertAtlasTexture(nTot, moe.top8_expert_ids, moe.expert_hits ?? {}, lCol);
      const wing = new THREE.Mesh(
        wingGeo,
        new THREE.MeshBasicMaterial({
          map: tex,
          transparent: true,
          opacity: isFocus ? 0.95 : 0.72,
          side: THREE.DoubleSide,
        }),
      );
      wing.position.copy(pos);
      wing.rotation.y = -0.38;
      this.expertAtlasGroup.add(wing);

      const frame = new THREE.LineSegments(
        wingBox,
        new THREE.LineBasicMaterial({
          color: lCol,
          transparent: true,
          opacity: isFocus ? 0.85 : 0.32,
        }),
      );
      frame.position.copy(pos);
      frame.rotation.y = -0.38;
      this.expertAtlasGroup.add(frame);

      this.registerClickable(
        wing,
        {
          kind: 'expert_atlas',
          layerIdx: l,
          label: `Слой ${l + 1} · Атлас ${nTot} экспертов и SwiGLU`,
        },
        pos,
        new THREE.Vector3(2.2, 1.2, 0.16),
        wing.rotation,
      );

      if (isFocus || l === 0 || l === this.nLayers - 1) {
        const swPct = moe.swiglu ? ` · SwiGLU ${moe.swiglu.gate_open_pct.toFixed(0)}%` : '';
        const used = moe.unique_experts_used ?? moe.top8_expert_ids.length;
        const lbl = this.createTextLabel(`ATLAS ${used}/${nTot}${swPct}`, 'txt-sub', () => {
          this.selectAndFocus(
            {
              kind: 'expert_atlas',
              layerIdx: l,
              label: `Слой ${l + 1} · Атлас ${nTot} экспертов и SwiGLU`,
            },
            pos,
            new THREE.Vector3(2.2, 1.2, 0.16),
            wing.rotation,
          );
        });
        lbl.element.style.color = isFocus ? '#fde047' : `#${lCol.getHexString()}`;
        lbl.element.style.opacity = isFocus ? '1' : '0.68';
        lbl.position.set(pos.x + 0.15, pos.y + 0.72, pos.z);
        this.expertAtlasGroup.add(lbl);
      }
    }
  }

  private renderAttributionGauges(step: TokenStepTrace, clampedStage: number): void {
    this.clearGroupDeep(this.attributionGroup);
    const totalW = 1.46;
    const barH = 0.085;

    for (let l = 0; l < this.nLayers; l++) {
      const attr = step.layers[l]?.attribution;
      if (!attr) continue;
      const y = this.layerY[l] - 0.18;
      const z = 0.56;
      const reached = clampedStage > 0;
      const op = reached ? 0.88 : 0.25;

      const aW = Math.max(0.06, totalW * attr.attn_share);
      const mW = Math.max(0.06, totalW * attr.moe_share);

      // Left bar: Attention Δh (cyan)
      const aMesh = new THREE.Mesh(
        new THREE.BoxGeometry(aW, barH, 0.06),
        new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          transparent: true,
          opacity: op,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        }),
      );
      aMesh.position.set(-totalW / 2 + aW / 2, y, z);
      this.attributionGroup.add(aMesh);

      // Right bar: MoE Δh (solar orange)
      const mMesh = new THREE.Mesh(
        new THREE.BoxGeometry(mW, barH, 0.06),
        new THREE.MeshBasicMaterial({
          color: 0xf97316,
          transparent: true,
          opacity: op,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        }),
      );
      mMesh.position.set(totalW / 2 - mW / 2, y, z);
      this.attributionGroup.add(mMesh);

      const pos = new THREE.Vector3(0, y, z);
      const hit = new THREE.Mesh(
        new THREE.BoxGeometry(totalW + 0.2, 0.34, 0.25),
        new THREE.MeshBasicMaterial({ visible: false }),
      );
      hit.position.copy(pos);
      this.attributionGroup.add(hit);
      this.registerClickable(
        hit,
        { kind: 'attribution', layerIdx: l, label: `Слой ${l + 1} · Вклад Δh (Attention vs MoE)` },
        pos,
      );

      const aPct = Math.round(attr.attn_share * 100);
      const mPct = 100 - aPct;
      const lbl = this.createHtmlLabel(
        `<span style="color:#38bdf8;">A ${aPct}%</span><span style="color:#64748b;"> ⇄ </span><span style="color:#fb923c;">${mPct}% M</span>`,
        'txt-attr-mini',
        () => {
          this.selectAndFocus(
            { kind: 'attribution', layerIdx: l, label: `Слой ${l + 1} · Вклад Δh (Attention vs MoE)` },
            pos,
          );
        },
      );
      lbl.position.set(0, y - 0.17, z + 0.06);
      this.attributionGroup.add(lbl);
    }
  }

  private renderSamplingCutoffPlane(
    s: SamplingInfo,
    candStartX: number,
    candSpacing: number,
    candCount: number,
    railY: number,
  ): void {
    this.clearGroupDeep(this.samplingPlaneGroup);
    const minPThr = s.min_p_threshold ?? 0;
    const topPThr = s.top_p_cutoff_prob ?? 0;
    const hasFiltered = s.candidates.some((c) => Boolean(c.filtered_by));
    const effThr = Math.max(minPThr, topPThr);
    if (effThr <= 0.0002 && !hasFiltered) return;

    const spanW = Math.max(3.6, candCount * candSpacing + 0.6);
    const planeY = railY + Math.max(0.18, Math.min(2.2, effThr * 2.35));

    const plane = new THREE.Mesh(
      new THREE.PlaneGeometry(spanW, 0.92),
      new THREE.MeshBasicMaterial({
        color: 0xf43f5e,
        transparent: true,
        opacity: 0.14,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    plane.rotation.x = -Math.PI / 2;
    plane.position.set(0, planeY, 0);
    this.samplingPlaneGroup.add(plane);

    const frame = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(spanW, 0.015, 0.92)),
      new THREE.LineBasicMaterial({ color: 0xfb7185, transparent: true, opacity: 0.72 }),
    );
    frame.position.set(0, planeY, 0);
    this.samplingPlaneGroup.add(frame);

    const focusP = new THREE.Vector3(0, planeY, 0);
    this.registerClickable(
      plane,
      { kind: 'sampling_filters', label: 'Плоскость отсечения (Top-P / Min-P / Rep.Penalty)' },
      focusP,
      new THREE.Vector3(spanW + 0.15, 0.14, 1.05),
    );

    const tagParts: string[] = [];
    if (minPThr > 0.0002) tagParts.push(`Min-P ≥${formatProb(minPThr)}`);
    if ((s.top_p ?? 1) < 0.999) tagParts.push(`Top-P ${s.top_p?.toFixed(2)}`);
    if ((s.repetition_penalty ?? 1) > 1.005) tagParts.push(`Rep ×${s.repetition_penalty?.toFixed(2)}`);
    const cutText = `✂ ${tagParts.join(' · ') || 'Отсечение'}`;

    const lbl = this.createTextLabel(cutText, 'txt-fault', () => {
      this.selectAndFocus(
        { kind: 'sampling_filters', label: 'Плоскость отсечения (Top-P / Min-P / Rep.Penalty)' },
        focusP,
        new THREE.Vector3(spanW + 0.15, 0.14, 1.05),
      );
    });
    lbl.element.style.color = '#fda4af';
    lbl.position.set(candStartX + (candCount - 1) * candSpacing + 1.45, planeY + 0.08, 0);
    this.samplingPlaneGroup.add(lbl);
  }

  public focusSummit(): void {
    const target = new THREE.Vector3(0, this.summitY + 1.15, 0);
    this.desiredTarget.copy(target);
    this.isAnimatingTarget = true;
  }

  public previewSummitSampling(sampling: SamplingInfo): void {
    this.clearGroupDeep(this.summitGroup);
    this.renderSummitManifold(sampling, undefined, true);
    this.applyVisibility();
  }

  private renderSummitManifold(
    sampling: SamplingInfo,
    streams?: BezierStreamSpec[],
    isPreview = false,
  ): void {
    const hotPeak = getThermalColor(1.0);
    const goldPeak = new THREE.Color(0xfde047);
    const cryoRawCol = new THREE.Color(0x38bdf8);
    const cands = sampling.candidates.slice(0, 8);
    const candSpacing = 1.32;
    const railY = this.summitY + 0.35;
    const candStartX = -((cands.length - 1) * candSpacing) / 2;
    const summitLineSpecs: FlowLineSpec[] = [];

    if (cands.length > 1) {
      const railLeft = new THREE.Vector3(candStartX, railY, 0);
      const railRight = new THREE.Vector3(candStartX + (cands.length - 1) * candSpacing, railY, 0);
      this.summitGroup.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([railLeft, railRight]),
          new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.38 }),
        ),
      );
    }

    // Explicit axis title & dual-bar legend right beside the rail!
    const axisLbl = this.createTextLabel(
      isPreview
        ? `⚡ ПРЕДПРОСМОТР · T=${sampling.temperature.toFixed(2)} · K=${sampling.top_k} · P=${(sampling.top_p ?? 1).toFixed(2)}`
        : `ТОП-${cands.length} КАНДИДАТОВ ИЗ СЛОВАРЯ (по убыванию)`,
      'txt-sub',
      () =>
        this.selectAndFocus(
          { kind: 'sampling_filters', label: 'Топ-8 кандидатов и фильтры выборки' },
          new THREE.Vector3(0, railY + 0.75, 0),
          new THREE.Vector3(cands.length * candSpacing + 0.5, 2.2, 0.8),
        ),
    );
    axisLbl.element.style.color = isPreview ? '#fde047' : '#94a3b8';
    axisLbl.element.style.opacity = isPreview ? '0.98' : '0.78';
    axisLbl.position.set(0, railY - 0.54, 0.12);
    this.summitGroup.add(axisLbl);

    const legendLbl = this.createHtmlLabel(
      `<span style="color:#38bdf8;">□ до T (сырой шанс)</span><span style="color:#475569;"> · </span><span style="color:#fbbf24;">■ после T и фильтров</span>`,
      'txt-attr-mini',
    );
    legendLbl.position.set(0, railY - 0.78, 0.12);
    this.summitGroup.add(legendLbl);

    cands.forEach((cand, idx) => {
      const bx = candStartX + idx * candSpacing;
      const isChosen = cand.is_chosen;
      const deviated = isChosen && sampling.deviated_from_greedy;
      const isFiltered = Boolean(cand.filtered_by) && !isChosen;
      const visualProb = isFiltered ? (cand.pre_prob ?? cand.raw_prob) : cand.prob;
      const isSignificant = cand.prob >= 0.01 || isChosen;
      const hasRawShell = cand.raw_prob >= 0.008;
      const rawH = hasRawShell ? Math.max(0.14, cand.raw_prob * 2.35) : 0;

      const spireCol = isFiltered
        ? new THREE.Color(0xf43f5e)
        : deviated
          ? new THREE.Color(0xf43f5e)
          : isChosen
            ? goldPeak
            : hotPeak;

      const anchorPos = new THREE.Vector3(bx, railY, 0);
      const fanCtrl = new THREE.Vector3(bx * 0.38, (this.lmHeadPos.y + railY) * 0.52, 0);
      if (isChosen) {
        this.chosenSpireAnchor.copy(anchorPos);
        this.chosenFanCtrl.copy(fanCtrl);
      }

      const fanPts = new THREE.QuadraticBezierCurve3(this.lmHeadPos, fanCtrl, anchorPos).getPoints(22);

      if (isSignificant) {
        summitLineSpecs.push({
          key: `summit:fan:${idx}`,
          p0: this.lmHeadPos.clone(),
          p1: fanCtrl,
          p2: anchorPos,
          colorA: hotPeak,
          colorB: spireCol,
          speed: 1.05,
          density: 2.0,
          baseAlpha: isChosen ? 0.52 : 0.22,
          pulseAlpha: isChosen ? 0.92 : 0.52,
        });

        if (streams && this.vis.summit) {
          streams.push({
            key: `summit:fan:${idx}`,
            group: 'summit_fan',
            p0: this.lmHeadPos.clone(),
            p1: fanCtrl,
            p2: anchorPos,
            colorA: hotPeak,
            colorB: spireCol,
            count: isChosen ? 36 : Math.max(8, Math.round(cand.prob * 34)),
            speed: 0.72,
            size: isChosen ? 1.55 : 1.15,
            spread: 0.022,
          });
        }
      } else {
        this.summitGroup.add(
          new THREE.Line(
            new THREE.BufferGeometry().setFromPoints(fanPts),
            new THREE.LineBasicMaterial({
              color: hasRawShell ? 0x0284c7 : isFiltered ? 0x881337 : 0x334155,
              transparent: true,
              opacity: hasRawShell ? 0.34 : isFiltered ? 0.28 : 0.16,
            }),
          ),
        );
      }

      // Precision Anchor Pinpoint on the rail
      const anchorPin = new THREE.Mesh(
        new THREE.OctahedronGeometry(isChosen ? 0.075 : 0.04, 0),
        new THREE.MeshBasicMaterial({
          color: isSignificant
            ? spireCol
            : hasRawShell
              ? cryoRawCol
              : isFiltered
                ? new THREE.Color(0xf43f5e)
                : new THREE.Color(0x475569),
        }),
      );
      anchorPin.position.copy(anchorPos);
      this.summitGroup.add(anchorPin);

      // Rank tag right below each slot on the rail (#1 лидер, #2 .. #8)
      const rankLbl = this.createTextLabel(idx === 0 ? '#1 лидер' : `#${idx + 1}`, 'txt-rank');
      rankLbl.element.style.color = isChosen
        ? '#fde047'
        : isSignificant
          ? '#fb923c'
          : hasRawShell
            ? '#7dd3fc'
            : '#475569';
      rankLbl.position.set(bx, railY - 0.22, 0.05);
      this.summitGroup.add(rankLbl);

      // OUTER CRYO-CYAN SHELL: True raw model confidence BEFORE Temperature & Filters (T = 1.0)!
      if (hasRawShell) {
        const rawWire = new THREE.LineSegments(
          new THREE.EdgesGeometry(new THREE.BoxGeometry(0.28, rawH, 0.28)),
          new THREE.LineBasicMaterial({
            color: cryoRawCol,
            transparent: true,
            opacity: isSignificant ? 0.3 : 0.52,
          }),
        );
        rawWire.position.set(bx, railY + rawH / 2, 0);
        this.summitGroup.add(rawWire);
      }

      // INNER THERMAL SPIRE: Final probability AFTER Temperature & Top-K / Top-P / Min-P!
      const spireH = isSignificant
        ? Math.max(0.22, cand.prob * 2.35)
        : isFiltered
          ? Math.max(0.12, visualProb * 2.35)
          : 0.06;
      const spireTop = new THREE.Vector3(bx, railY + spireH, 0);

      if (isFiltered) {
        const ghostWire = new THREE.LineSegments(
          new THREE.EdgesGeometry(new THREE.BoxGeometry(0.15, spireH, 0.15)),
          new THREE.LineBasicMaterial({
            color: 0xf43f5e,
            transparent: true,
            opacity: 0.34,
          }),
        );
        ghostWire.position.set(bx, railY + spireH / 2, 0);
        this.summitGroup.add(ghostWire);
      } else if (isSignificant) {
        summitLineSpecs.push({
          key: `summit:spire:${idx}`,
          p0: anchorPos,
          p1: new THREE.Vector3(bx, railY + spireH * 0.5, 0),
          p2: spireTop,
          colorA: spireCol,
          colorB: spireCol,
          speed: 1.2,
          density: 1.6,
          baseAlpha: isChosen ? 0.88 : 0.44,
          pulseAlpha: isChosen ? 0.95 : 0.56,
        });

        const gaugeWire = new THREE.LineSegments(
          new THREE.EdgesGeometry(new THREE.BoxGeometry(0.17, spireH, 0.17)),
          new THREE.LineBasicMaterial({
            color: spireCol,
            transparent: true,
            opacity: isChosen ? 0.72 : 0.36,
          }),
        );
        gaugeWire.position.set(bx, railY + spireH / 2, 0);
        this.summitGroup.add(gaugeWire);

        const tipDiamond = new THREE.Mesh(
          new THREE.OctahedronGeometry(isChosen ? 0.085 : 0.055, 0),
          new THREE.MeshBasicMaterial({ color: spireCol }),
        );
        tipDiamond.position.copy(spireTop);
        this.summitGroup.add(tipDiamond);

        if (streams && this.vis.summit) {
          streams.push({
            key: `summit:spire:${idx}`,
            group: 'summit_spire',
            p0: anchorPos,
            p1: new THREE.Vector3(bx, railY + spireH * 0.5, 0),
            p2: spireTop,
            colorA: spireCol,
            colorB: spireCol,
            count: isChosen ? 22 : 10,
            speed: 0.85,
            size: isChosen ? 1.5 : 1.15,
            spread: 0.015,
          });
        }

        if (isChosen) {
          const ansBase = new THREE.Vector3(0, this.summitY + 3.46, 0);
          const ansCtrl = new THREE.Vector3(bx * 0.5, (spireTop.y + ansBase.y) * 0.5, 0);
          summitLineSpecs.push({
            key: 'summit:chosen->ans',
            p0: spireTop,
            p1: ansCtrl,
            p2: ansBase,
            colorA: spireCol,
            colorB: new THREE.Color(0xfef08a),
            speed: 1.15,
            density: 1.8,
            baseAlpha: 0.42,
            pulseAlpha: 0.92,
          });
          if (streams && this.vis.summit) {
            streams.push({
              key: 'summit:chosen->ans',
              group: 'summit_ans',
              p0: spireTop,
              p1: ansCtrl,
              p2: ansBase,
              colorA: spireCol,
              colorB: new THREE.Color(0xfef08a),
              count: 26,
              speed: 0.82,
              size: 1.5,
              spread: 0.02,
            });
          }
        }
      }

      const topBarH = Math.max(spireH, rawH);
      const labelAnchorY = railY + topBarH;
      const focusCenter = new THREE.Vector3(bx, railY + topBarH / 2, 0);
      const hitBar = new THREE.Mesh(
        new THREE.BoxGeometry(0.65, Math.max(0.55, topBarH + 0.45), 0.5),
        new THREE.MeshBasicMaterial({ visible: false }),
      );
      hitBar.position.copy(focusCenter);
      this.summitGroup.add(hitBar);
      this.registerClickable(
        hitBar,
        {
          kind: isFiltered ? 'sampling_filters' : 'sampling',
          candidateIdx: idx,
          label: `Кандидат #${idx + 1} «${formatTokenGlyph(cand.display)}» (${formatProb(cand.prob)} · до T: ${formatProb(cand.raw_prob)})`,
        },
        focusCenter,
        new THREE.Vector3(0.46, Math.max(0.42, topBarH + 0.16), 0.46),
      );

      const wordSafe = formatTokenGlyph(cand.display)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
      const filtTag =
        cand.filtered_by === 'min_p'
          ? '✕MinP'
          : cand.filtered_by === 'top_p'
            ? '✕TopP'
            : cand.filtered_by === 'top_k'
              ? '✕TopK'
              : '';
      const repTag = cand.rep_penalized ? ' ↺' : '';
      const probSafe = isFiltered ? filtTag : `${formatProb(cand.prob)}${repTag}`;
      const showRawHint =
        (Math.abs(cand.raw_prob - cand.prob) >= 0.02 && cand.raw_prob >= 0.01) ||
        (isFiltered && cand.raw_prob >= 0.01);
      const rawHintHtml = showRawHint
        ? `<span class="cand-raw">до T: ${formatProb(cand.raw_prob)}</span>`
        : '';

      const cls = isChosen
        ? deviated
          ? 'txt-cand chosen deviated'
          : 'txt-cand chosen'
        : isFiltered
          ? 'txt-cand filtered'
          : 'txt-cand';

      const cLbl = this.createHtmlLabel(
        `<span class="cand-word">${wordSafe}</span><span class="cand-prob">${probSafe}</span>${rawHintHtml}`,
        cls,
        () => {
          this.selectAndFocus(
            {
              kind: isFiltered ? 'sampling_filters' : 'sampling',
              candidateIdx: idx,
              label: `Кандидат #${idx + 1} «${formatTokenGlyph(cand.display)}» (${probSafe})`,
            },
            focusCenter,
            new THREE.Vector3(0.46, Math.max(0.42, topBarH + 0.16), 0.46),
          );
        },
      );
      cLbl.position.set(bx, labelAnchorY + (showRawHint ? 0.44 : 0.34), 0);
      this.summitGroup.add(cLbl);
    });

    this.summitFlowLines.syncLines(summitLineSpecs, this.clock.getElapsedTime());
    this.renderSamplingCutoffPlane(sampling, candStartX, candSpacing, cands.length, railY);
  }

  public setLoopedArchMode(isLooped: boolean): void {
    this.isLoopedArch = isLooped;
    const loopLabels = [
      'L1 · ENTRY',
      'L2 · LOOP 1/3',
      'L3 · LOOP 2/3 ⟳',
      'L4 · LOOP 3/3 ⟳',
      'L5 · SWA 1024',
      'L6 · GLOBAL 1M',
    ];
    this.layerLabels.forEach((lbl, idx) => {
      lbl.element.textContent = isLooped ? (loopLabels[idx] || `L${idx + 1}`) : `L${idx + 1}`;
    });
    if (isLooped) {
      this.renderLoopedCoreConduit(null);
    } else {
      this.clearGroupDeep(this.loopCoreGroup);
    }
  }

  private renderLoopedCoreConduit(
    loopCore: LoopCoreTrace | null | undefined,
    streams?: BezierStreamSpec[],
  ): void {
    this.clearGroupDeep(this.loopCoreGroup);
    const active = loopCore ? loopCore.active : this.isLoopedArch;
    const loopLineSpecs: FlowLineSpec[] = [];
    if (!active || this.layerY.length < 4) {
      this.loopFlowLines.syncLines([], this.clock.getElapsedTime());
      return;
    }

    // Update shelf rim labels dynamically if layer_meta provided
    if (loopCore?.layer_meta) {
      loopCore.layer_meta.forEach((lm, idx) => {
        if (this.layerLabels[idx]) {
          this.layerLabels[idx].element.textContent = lm.label;
        }
      });
    }

    const magenta = new THREE.Color(0xd946ef);
    const cyan = new THREE.Color(0x22d3ee);
    const y1 = this.layerY[1];
    const y2 = this.layerY[2];
    const y3 = this.layerY[3];

    // 1) Shared-Weight Holographic Bracket enclosing Shelves L2..L4 (the SAME 12 physical layers run 3x!)
    const bracketX = -7.82;
    const bracketZ = -1.95;
    const outerLoopPts = [
      new THREE.Vector3(bracketX + 0.55, y1 - 0.35, bracketZ),
      new THREE.Vector3(bracketX, y1 - 0.35, bracketZ),
      new THREE.Vector3(bracketX, y3 + 0.35, bracketZ),
      new THREE.Vector3(bracketX + 0.55, y3 + 0.35, bracketZ),
    ];
    this.loopCoreGroup.add(
      this.createFlowLine(outerLoopPts, cyan, magenta, {
        speed: 0.75,
        density: 2.2,
        baseAlpha: 0.36,
        pulseAlpha: 0.85,
      }),
    );

    // Outer recirculation spine sweeping from top of Pass 3 back down to entry of Pass 1 (Shared Weights!)
    const retTop = new THREE.Vector3(-7.65, y3 + 0.15, -1.95);
    const retCtrl = new THREE.Vector3(-9.35, (y1 + y3) * 0.5, -2.65);
    const retBot = new THREE.Vector3(-7.65, y1 - 0.15, -1.95);
    loopLineSpecs.push({
      key: 'loop:ret',
      p0: retTop,
      p1: retCtrl,
      p2: retBot,
      colorA: magenta,
      colorB: cyan,
      speed: 0.95,
      density: 2.6,
      baseAlpha: 0.28,
      pulseAlpha: 0.88,
    });
    if (streams && this.vis.loopCore) {
      streams.push({
        key: 'loop:ret',
        group: 'loop',
        p0: retTop,
        p1: retCtrl,
        p2: retBot,
        colorA: magenta,
        colorB: cyan,
        count: 34,
        speed: 0.62,
        size: 1.5,
        spread: 0.04,
      });
    }

    const coreBeaconPos = new THREE.Vector3(-8.55, (y1 + y3) * 0.5, -2.35);
    const coreLbl = this.createHtmlLabel(
      `<div class="txt-tok-wrap">
        <span class="txt-tok" style="color:#f0abfc;font-weight:700;">⟳ LOOPED CORE · 3×12</span>
        <span class="txt-tok-weight" style="color:#67e8f9;">Общие веса L7–L18 (48 логич.)</span>
      </div>`,
      '',
      () =>
        this.selectAndFocus(
          { kind: 'loop_core', label: 'Циклическое ядро Inkling-2-Mini (3×12)' },
          coreBeaconPos,
          new THREE.Vector3(1.1, 1.1, 1.1),
        ),
    );
    coreLbl.position.copy(coreBeaconPos);
    this.loopCoreGroup.add(coreLbl);

    // 2) Cross-Pass MessageGate Recirculation Arcs: Pass 1 -> MessageGate #1 -> Pass 2 -> MessageGate #2 -> Pass 3!
    const pairs: Array<{ fromY: number; toY: number; passIdx: number }> = [
      { fromY: y1, toY: y2, passIdx: 2 },
      { fromY: y2, toY: y3, passIdx: 3 },
    ];
    pairs.forEach(({ fromY, toY, passIdx }) => {
      const pInfo = loopCore?.passes?.find((p) => p.pass_idx === passIdx);
      const gateDelta = pInfo?.msg_gate_delta ?? 0.18;
      const pStart = new THREE.Vector3(-0.35, fromY + 0.1, 0.35);
      const gatePos = new THREE.Vector3(-1.55, (fromY + toY) * 0.5, 2.38);
      const pEnd = new THREE.Vector3(-0.35, toY - 0.1, 0.35);

      const arc1Ctrl = new THREE.Vector3(-1.35, fromY + 0.45, 1.75);
      const arc2Ctrl = new THREE.Vector3(-1.35, toY - 0.45, 1.75);
      loopLineSpecs.push({
        key: `loop:arc1:${passIdx}`,
        p0: pStart,
        p1: arc1Ctrl,
        p2: gatePos,
        colorA: cyan,
        colorB: magenta,
        speed: 1.1,
        density: 2.0,
        baseAlpha: 0.3,
        pulseAlpha: 0.88,
      });
      loopLineSpecs.push({
        key: `loop:arc2:${passIdx}`,
        p0: gatePos,
        p1: arc2Ctrl,
        p2: pEnd,
        colorA: magenta,
        colorB: cyan,
        speed: 1.1,
        density: 2.0,
        baseAlpha: 0.3,
        pulseAlpha: 0.88,
      });

      // MessageGate Diamond Node!
      const mgMesh = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.19, 0),
        this.makeFresnelMaterial(magenta, 1.15 + Math.min(0.9, gateDelta * 2.5)),
      );
      mgMesh.position.copy(gatePos);
      this.loopCoreGroup.add(mgMesh);
      this.registerClickable(
        mgMesh,
        { kind: 'loop_core', label: `MessageGate → Проход ${passIdx}/3 (Inkling-2-Mini)` },
        gatePos,
        new THREE.Vector3(0.56, 0.56, 0.56),
      );

      const mgLbl = this.createTextLabel(
        `MsgGate #${passIdx - 1}${pInfo ? ` · Δ${Math.round(gateDelta * 100)}%` : ''}`,
        'txt-sub',
        () =>
          this.selectAndFocus(
            { kind: 'loop_core', label: `MessageGate → Проход ${passIdx}/3 (Inkling-2-Mini)` },
            gatePos,
            new THREE.Vector3(0.56, 0.56, 0.56),
          ),
      );
      mgLbl.element.style.color = '#f0abfc';
      mgLbl.position.set(gatePos.x - 0.12, gatePos.y + 0.34, gatePos.z + 0.15);
      this.loopCoreGroup.add(mgLbl);

      if (streams && this.vis.loopCore) {
        streams.push({
          key: `loop:arc1:${passIdx}`,
          group: 'loop',
          p0: pStart,
          p1: arc1Ctrl,
          p2: gatePos,
          colorA: cyan,
          colorB: magenta,
          count: 18,
          speed: 0.78,
          size: 1.4,
          spread: 0.03,
        });
        streams.push({
          key: `loop:arc2:${passIdx}`,
          group: 'loop',
          p0: gatePos,
          p1: arc2Ctrl,
          p2: pEnd,
          colorA: magenta,
          colorB: cyan,
          count: 18,
          speed: 0.78,
          size: 1.4,
          spread: 0.03,
        });
      }
    });
    this.loopFlowLines.syncLines(loopLineSpecs, this.clock.getElapsedTime());
  }

  public renderInferenceStep(
    step: TokenStepTrace,
    stageIdx: number,
    _faultMode: FaultMode,
    disabledHistoryTurns?: Array<{ prompt: string; fullAnswer: string }>,
    staticRagText?: string,
  ): void {
    const traceLayers = step.layers.length;
    const traceHeads = step.layers[0]?.attention.last_token_heads.length || 4;
    const traceExperts = step.layers[0]?.moe.router_probs.length || 4;
    this.configureArchitecture(traceLayers, traceHeads, traceExperts);

    const wasNotBuilt = !this.towerBuilt;
    this.phase = 'active';
    this.towerBuilt = true;
    this.prefillWaveActive = false;
    for (let i = 0; i < this.layerTargetReveal.length; i++) {
      this.layerTargetReveal[i] = 1;
    }
    this.summitTargetReveal = 1;
    if (this.hasAnswerVisible) {
      this.answerTargetReveal = 1;
      this.answerPendingReveal = false;
    }
    if (wasNotBuilt && !this.userHasMovedCamera) {
      this.frameCameraForCurrentState();
    }

    const clampedStage = Math.max(0, Math.min(stageIdx, step.micro_stages.length - 1));
    const activeStage = step.micro_stages[clampedStage];
    this.activeStageKind = activeStage.kind;
    this.activeStageLayer = activeStage.layer_idx;
    if (step.vision) {
      this.visionStage.updateStepFocus(step.vision);
    }

    this.clearGroupDeep(this.dynamicLinesGroup);
    this.clearGroupDeep(this.memoryLinesGroup);
    this.clearGroupDeep(this.attnLinesGroup);
    this.clearGroupDeep(this.moeLinesGroup);
    this.clearGroupDeep(this.summitGroup);

    const streams: BezierStreamSpec[] = [];
    const dynLineSpecs: FlowLineSpec[] = [];
    const moeLineSpecs: FlowLineSpec[] = [];
    const attnLineSpecs: FlowLineSpec[] = [];
    const coldBlue = getThermalColor(0.02);

    const focusLayer =
      activeStage.layer_idx >= 0 && activeStage.layer_idx < this.nLayers
        ? activeStage.layer_idx
        : this.nLayers - 1;
    const attnFocus = step.layers[focusLayer].attention;
    const meanAttn = attnFocus.last_token_mean;

    // 1. Persistent Smooth Bottom Token Runway (no clearGroupDeep jitter!)
    const seq = step.sequence_tokens;
    const visTokens = this.selectVisibleTokens(seq, step.sep_pos);
    const spacing = Math.min(0.98, 15.2 / Math.max(1, visTokens.length));
    const startX = -((visTokens.length - 1) * spacing) / 2 - 0.4;

    const xraySeq = activeStage.logit_lens?.seq_tokens ?? [];
    const tokenTargets: TokenVisualTarget[] = [];

    visTokens.forEach((tok, idx) => {
      const tx = startX + idx * spacing;
      const isLastQuery = tok.pos === seq.length - 1;
      const isGen = tok.role === 'generated';
      const wAttn = meanAttn[tok.pos] ?? 0;

      const tokCol = isLastQuery
        ? new THREE.Color(0xfef08a)
        : isGen
          ? new THREE.Color(0x2dd4bf)
          : new THREE.Color(0x38bdf8);

      const pillarH = isLastQuery ? 0.34 : 0.05 + wAttn * 1.15;
      const weightText = isLastQuery
        ? 'Q · запрос'
        : wAttn >= 0.03
          ? `${Math.round(wAttn * 100)}%`
          : '';
      const cls = isLastQuery ? 'txt-tok active' : isGen ? 'txt-tok gen' : 'txt-tok';
      const xray = xraySeq[tok.pos];

      tokenTargets.push({
        key: `tok:${tok.pos}:${tok.id}`,
        pos: tok.pos,
        id: tok.id,
        display: formatTokenGlyph(tok.display),
        subText: weightText,
        subClass: cls,
        x: tx,
        width: spacing,
        pillarH,
        color: tokCol,
        pillarOpacity: isLastQuery ? 0.42 : 0.08 + Math.min(0.65, wAttn * 1.2),
        frameOpacity: isLastQuery ? 0.9 : 0.22 + Math.min(0.65, wAttn * 1.3),
        showPin: wAttn >= 0.05 || isLastQuery,
        showFeeder: !isGen,
        barcodeTexture: xray?.barcode ? this.makeBarcodeTexture(xray.barcode, tokCol) : null,
        clickableMeta: {
          element: {
            kind: 'embedding',
            tokenPos: tok.pos,
            label: `Токен [${tok.pos}] «${tok.display}» (ID ${tok.id})`,
          },
          label: tok.display,
        },
      });
    });

    const tokenEmitterTips = this.tokenRunway.syncTokens(tokenTargets);
    const lastSeqPos = seq[seq.length - 1]?.pos;
    if (lastSeqPos !== undefined) {
      const qTip = tokenEmitterTips.get(lastSeqPos);
      if (qTip) this.lastActiveTokenPos.copy(qTip);
    }

    // Active Query Token (Q) sends its primary representation straight into Base of Residual Spine!
    const l0Base = new THREE.Vector3(0, this.layerY[0], 0);
    const qCtrl = new THREE.Vector3(this.lastActiveTokenPos.x * 0.45, 1.45, 1.0);
    dynLineSpecs.push({
      key: 'q->L0',
      p0: this.lastActiveTokenPos.clone(),
      p1: qCtrl,
      p2: l0Base,
      colorA: new THREE.Color(0xfef08a),
      colorB: getThermalColor(1 / (this.nLayers + 1)),
      speed: 0.9,
      density: 2.2,
      baseAlpha: 0.32,
      pulseAlpha: 0.75,
    });
    streams.push({
      key: 'q->L0',
      group: 'spine',
      p0: this.lastActiveTokenPos.clone(),
      p1: qCtrl,
      p2: l0Base,
      colorA: new THREE.Color(0xfef08a),
      colorB: getThermalColor(1 / (this.nLayers + 1)),
      count: 34,
      speed: 0.58,
      size: 1.5,
      spread: 0.04,
    });

    // 2. Update Smooth Targets for All Transformer Layers & Frosted Shelves
    for (let l = 0; l < this.nLayers; l++) {
      const lData = step.layers[l];
      const y = this.layerY[l];
      const tLayer = (l + 1) / (this.nLayers + 1);
      const lColor = getThermalColor(tLayer);
      const nextColor = getThermalColor((l + 2) / (this.nLayers + 1));
      const targets = this.layerNodeTargets[l];

      const layerReached =
        clampedStage === 0
          ? false
          : activeStage.layer_idx >= l || activeStage.kind === 'sample';

      if (targets) {
        targets.shelfBoost = l === focusLayer ? 1.0 : layerReached ? 0.55 : 0.18;
      }

      if (layerReached) {
        const yNext = l < this.nLayers - 1 ? this.layerY[l + 1] : this.lmHeadPos.y;
        streams.push({
          key: `spine:${l}`,
          group: 'spine',
          p0: new THREE.Vector3(0, y, 0),
          p1: new THREE.Vector3(0, (y + yNext) * 0.5, 0),
          p2: new THREE.Vector3(0, yNext, 0),
          colorA: lColor,
          colorB: nextColor,
          count: 28,
          speed: 0.68,
          size: 1.45,
          spread: 0.035,
        });
      }

      const headWeights = lData.attention.last_token_heads;
      for (let h = 0; h < this.nHeads; h++) {
        const peak = Math.max(...(headWeights[h] || [0.25]));
        if (targets) {
          targets.headColors[h].copy(lData.attention.fault ? new THREE.Color(0xf59e0b) : lColor);
          targets.headIntensities[h] = layerReached ? 0.7 + peak * 0.95 : 0.25;
        }
      }

      const hasResFault = Boolean(lData.residual_fault);
      if (targets) {
        targets.resColor.copy(hasResFault ? new THREE.Color(0xf43f5e) : lColor);
        targets.resIntensity = layerReached ? (hasResFault ? 1.85 : 1.25) : 0.3;
      }
      (this.faultRings[l].material as THREE.MeshBasicMaterial).opacity =
        hasResFault && layerReached ? 0.88 : 0;

      const topThought = lData.post_moe_lens[0];
      const lensEl = this.lensLabels[l].element;
      if (topThought) {
        lensEl.textContent = `${hasResFault ? '⚡ ' : ''}${formatTokenGlyph(topThought.display)} ${formatProb(topThought.prob)}`;
        lensEl.style.color = hasResFault ? '#fb7185' : `#${lColor.getHexString()}`;
        lensEl.dataset.baseOpacity = layerReached ? '0.96' : '0.32';
      }

      // MoE Router & Experts
      const moe = lData.moe;
      const selectedSet = new Set(moe.selected_experts);
      const disabledSet = new Set((moe.fault?.disabled_experts as number[] | undefined) ?? []);

      if (targets) {
        targets.routerColor.copy(moe.fault ? new THREE.Color(0xc084fc) : lColor);
        targets.routerIntensity = layerReached ? 1.25 : 0.32;
      }

      for (let e = 0; e < this.nExperts; e++) {
        const ez = -1.75 + (this.nExperts > 1 ? (e / (this.nExperts - 1)) * 3.5 : 0);
        const ex = 5.25;
        const prob = moe.router_probs[e] ?? 0;
        const realEid = moe.real_expert_ids?.[e];
        const eTag = realEid !== undefined ? `E#${realEid}` : `E${e + 1}`;
        const isSel = selectedSet.has(e) && layerReached;
        const isDis = disabledSet.has(e);

        const lblEl = this.expertLabels[l][e].element;

        const pStart = new THREE.Vector3(2.25, y, 0);
        const pMid = new THREE.Vector3(3.75, y + 0.14, ez * 0.55);
        const pEnd = new THREE.Vector3(ex, y, ez);
        const curvePts = new THREE.QuadraticBezierCurve3(pStart, pMid, pEnd).getPoints(20);

        if (isDis) {
          if (targets) {
            targets.expertColors[e].setHex(0xf43f5e);
            targets.expertIntensities[e] = 0.7;
            targets.expertScales[e] = 0.85;
          }
          lblEl.textContent = `✕ ${eTag}`;
          lblEl.style.color = '#fb7185';
          lblEl.dataset.baseOpacity = '0.85';
        } else if (isSel) {
          const isForced = moe.fault && moe.fault.forced_expert === e;
          const activeCol = isForced ? new THREE.Color(0xc084fc) : lColor;
          if (targets) {
            targets.expertColors[e].copy(activeCol);
            targets.expertIntensities[e] = 1.45;
            targets.expertScales[e] = 0.95 + prob * 0.75;
          }

          lblEl.textContent = `${eTag} ${formatProb(prob)}`;
          lblEl.style.color = `#${activeCol.getHexString()}`;
          lblEl.dataset.baseOpacity = '1';

          moeLineSpecs.push({
            key: `moe:${l}:${e}`,
            p0: pStart,
            p1: pMid,
            p2: pEnd,
            colorA: lColor,
            colorB: nextColor,
            speed: 1.25,
            density: 2.2,
            baseAlpha: 0.32,
            pulseAlpha: 0.85,
          });

          const retMid = new THREE.Vector3(2.6, y + 0.36, ez * 0.5);
          const retEnd = new THREE.Vector3(0, y, 0);
          moeLineSpecs.push({
            key: `moe_ret:${l}:${e}`,
            p0: pEnd,
            p1: retMid,
            p2: retEnd,
            colorA: nextColor,
            colorB: nextColor,
            speed: 1.25,
            density: 2.0,
            baseAlpha: 0.18,
            pulseAlpha: 0.62,
          });

          if (this.vis.moe) {
            streams.push({
              key: `moe:${l}:${e}`,
              group: `moe:${l}`,
              p0: pStart,
              p1: pMid,
              p2: pEnd,
              colorA: lColor,
              colorB: nextColor,
              count: l === focusLayer ? 30 : 14,
              speed: 0.72 + prob * 0.32,
              size: 1.45,
              spread: 0.04,
            });
            if (l === focusLayer) {
              streams.push({
                key: `moe_ret:${l}:${e}`,
                group: 'moe_ret',
                p0: pEnd,
                p1: retMid,
                p2: retEnd,
                colorA: nextColor,
                colorB: nextColor,
                count: 22,
                speed: 0.78,
                size: 1.35,
                spread: 0.04,
              });
            }
          }
        } else {
          if (targets) {
            targets.expertColors[e].setHex(0x475569);
            targets.expertIntensities[e] = 0.18;
            targets.expertScales[e] = 0.72;
          }
          lblEl.textContent = `${eTag} ${formatProb(prob)}`;
          lblEl.style.color = '#64748b';
          lblEl.dataset.baseOpacity = '0.42';

          this.moeLinesGroup.add(
            new THREE.Line(
              new THREE.BufferGeometry().setFromPoints(curvePts),
              new THREE.LineBasicMaterial({ color: 0x1e293b, transparent: true, opacity: 0.16 }),
            ),
          );
        }
      }
    }

    // 3. Exact Per-Head Attention Addressing (Token Emitter Tip -> Exact Head H1..H4 Center -> W_O -> Residual)!
    const perHeadWeights = attnFocus.last_token_heads;
    const maskedSpan = attnFocus.fault?.masked_span as [number, number] | undefined;
    const focusThermal = getThermalColor((focusLayer + 1) / (this.nLayers + 1));
    const woCenter = this.attnOutCollectors[focusLayer].position.clone();
    const resCenter = new THREE.Vector3(0, this.layerY[focusLayer], 0);

    // Draw masked/blinded tokens if attention_blindness fault is active
    if (maskedSpan) {
      visTokens.forEach((tok) => {
        if (tok.pos >= maskedSpan[0] && tok.pos <= maskedSpan[1]) {
          const tip = tokenEmitterTips.get(tok.pos);
          if (!tip) return;
          const hMidPos = this.getHeadPosition(focusLayer, Math.floor(this.nHeads / 2));
          const ctrl = new THREE.Vector3(
            tip.x * 0.6 + hMidPos.x * 0.4,
            (tip.y + hMidPos.y) * 0.48,
            tip.z * 0.5,
          );
          const halfPts = new THREE.QuadraticBezierCurve3(tip, ctrl, hMidPos).getPoints(16).slice(0, 8);
          this.attnLinesGroup.add(
            new THREE.Line(
              new THREE.BufferGeometry().setFromPoints(halfPts),
              new THREE.LineBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.72 }),
            ),
          );
          const blindTxt = this.createTextLabel('✕ blind', 'txt-fault');
          blindTxt.position.copy(halfPts[6]);
          this.attnLinesGroup.add(blindTxt);
        }
      });
    }

    // Route each Head h individually into weight-ranked persistent slots so beams smoothly bend across tokens!
    for (let h = 0; h < this.nHeads; h++) {
      const headCenter = this.attnHeadMeshes[focusLayer][h].position.clone();
      const weightsForHead = perHeadWeights[h] || [];
      // Slight harmonic color shift per head around focusThermal so H1..H4 are distinct
      const headCol = focusThermal.clone().offsetHSL((h - (this.nHeads - 1) / 2) * 0.032, 0.05, 0.02);

      const headEntries: Array<{ tip: THREE.Vector3; wH: number }> = [];
      visTokens.forEach((tok) => {
        if (
          maskedSpan !== undefined &&
          tok.pos >= maskedSpan[0] &&
          tok.pos <= maskedSpan[1]
        ) {
          return;
        }
        const tip = tokenEmitterTips.get(tok.pos);
        if (!tip) return;
        const wH = weightsForHead[tok.pos] ?? 0;
        if (wH < 0.08) return;
        headEntries.push({ tip, wH });
      });
      headEntries.sort((a, b) => b.wH - a.wH);

      headEntries.forEach(({ tip, wH }, slotIdx) => {
        const ctrl = new THREE.Vector3(
          tip.x * 0.58 + headCenter.x * 0.42,
          (tip.y + headCenter.y) * 0.52 + 0.45,
          tip.z * 0.48 + headCenter.z * 0.52,
        );
        const routeKey = `attn:${h}:${slotIdx}`;
        attnLineSpecs.push({
          key: routeKey,
          p0: tip,
          p1: ctrl,
          p2: headCenter,
          colorA: coldBlue,
          colorB: headCol,
          speed: 0.82 + wH * 0.85,
          density: 2.3,
          baseAlpha: 0.1 + wH * 0.42,
          pulseAlpha: Math.min(0.92, 0.25 + wH * 1.1),
        });

        if (this.vis.attention) {
          streams.push({
            key: routeKey,
            group: `attn:${h}`,
            p0: tip,
            p1: ctrl,
            p2: headCenter,
            colorA: coldBlue,
            colorB: headCol,
            count: Math.max(6, Math.round(wH * 34)),
            speed: 0.55 + wH * 0.4,
            size: 1.25 + wH * 0.85,
            spread: 0.03,
          });
        }
      });

      // Stream from EACH Head's exact center -> W_O Collector!
      const outMid = new THREE.Vector3(
        (headCenter.x + woCenter.x) * 0.5,
        headCenter.y + 0.06,
        headCenter.z * 0.45,
      );
      if (this.vis.attention) {
        streams.push({
          key: `attn_wo:${h}`,
          group: 'attn_wo',
          p0: headCenter,
          p1: outMid,
          p2: woCenter,
          colorA: headCol,
          colorB: focusThermal,
          count: 11,
          speed: 0.78,
          size: 1.25,
          spread: 0.02,
        });
      }
    }

    // Stream from W_O Collector -> Residual Core (0, y, 0)!
    if (this.vis.attention) {
      streams.push({
        key: 'wo_res',
        group: 'attn_wo',
        p0: woCenter,
        p1: new THREE.Vector3(woCenter.x * 0.5, woCenter.y, 0),
        p2: resCenter,
        colorA: focusThermal,
        colorB: focusThermal,
        count: 24,
        speed: 0.85,
        size: 1.45,
        spread: 0.025,
      });
    }

    // 4. Precision Dual-Scale Summit Manifold (Raw T=1.0 outer shell + Final after T/Top-K/Top-P/Min-P)
    this.renderSummitManifold(step.sampling, streams, false);

    // 5. Render all Modern LLM 3D Mechanism Blocks + Memory Bank + Continuous Morphing Beams & Particles
    this.renderRoPEDials(visTokens, spacing, startX);
    this.renderGqaAndQkNorm(step, focusLayer);
    this.renderCausalMatrixAndSinks(step, focusLayer, streams, dynLineSpecs);
    this.renderExpertAtlasWings(step, focusLayer);
    this.renderAttributionGauges(step, clampedStage);
    this.renderActiveMemoryBank(step.memory, streams, disabledHistoryTurns);
    this.renderActiveRagPillar(step.rag, streams, staticRagText);
    this.renderLoopedCoreConduit(step.loop_core, streams);

    const nowT = this.clock.getElapsedTime();
    this.dynamicFlowLines.syncLines(dynLineSpecs, nowT);
    this.moeFlowLines.syncLines(moeLineSpecs, nowT);
    this.attnFlowLines.syncLines(attnLineSpecs, nowT);

    this.applyVisibility();
    this.buildBezierStreamParticles(streams, 'morph');
    this.updateSignalTrajectory(0.5);
  }

  private updateSignalTrajectory(sub: number): void {
    const k = this.activeStageKind;
    const l = Math.max(0, Math.min(this.nLayers - 1, this.activeStageLayer));
    const y = this.layerY[l] ?? TOKEN_Y;
    let pos = new THREE.Vector3(0, y, 0);
    let stageT = 0.0;

    if (k === 'embed') {
      pos.copy(this.lastActiveTokenPos).lerp(new THREE.Vector3(0, this.layerY[0], 0), sub * 0.75);
      stageT = 0.05;
    } else if (k === 'attention') {
      const start = this.getHeadPosition(l, Math.floor(this.nHeads / 2));
      const wo = new THREE.Vector3(-2.15, y, 0);
      const end = new THREE.Vector3(0, y, 0);
      if (sub < 0.5) pos.copy(start).lerp(wo, sub * 2.0);
      else pos.copy(wo).lerp(end, (sub - 0.5) * 2.0);
      stageT = (l + 0.7) / (this.nLayers + 1);
    } else if (k === 'router') {
      pos.set(0, y, 0).lerp(new THREE.Vector3(2.25, y, 0), sub);
      stageT = (l + 1.0) / (this.nLayers + 1);
    } else if (k === 'moe') {
      pos.set(5.25, y, 0).lerp(new THREE.Vector3(0, y, 0), sub);
      stageT = (l + 1.25) / (this.nLayers + 1);
    } else if (k === 'sample') {
      // Ride strictly along the exact Quadratic Bezier curve from LM Head into the chosen anchor!
      const curve = new THREE.QuadraticBezierCurve3(
        this.lmHeadPos,
        this.chosenFanCtrl,
        this.chosenSpireAnchor,
      );
      pos.copy(curve.getPoint(Math.max(0, Math.min(1, sub))));
      stageT = 1.0;
    }

    const col = getThermalColor(stageT);
    (this.signalOrb.material as THREE.ShaderMaterial).uniforms.uColor.value.copy(col);
    (this.signalHalo.material as THREE.MeshBasicMaterial).color.copy(col);

    this.signalOrb.position.copy(pos);
    this.signalHalo.position.copy(pos);
    this.slowMoLabel.position.copy(pos).add(new THREE.Vector3(0, 0.52, 0.35));
  }

  public renderTrainingStep(rec: TrainStepRecord): void {
    this.ensureExpandedForTraining();
    this.configureArchitecture(
      rec.layer_grads.length,
      this.nHeads,
      rec.expert_utilization[0]?.length || 4,
    );
    this.clearGroupDeep(this.dynamicLinesGroup);

    const streams: BezierStreamSpec[] = [];
    const hotGrad = new THREE.Color(0xf43f5e);
    const coolGrad = new THREE.Color(0x8b5cf6);

    streams.push({
      key: 'train:backprop_spine',
      p0: this.lmHeadPos.clone(),
      p1: new THREE.Vector3(0, this.lmHeadPos.y * 0.5, 0),
      p2: new THREE.Vector3(0, TOKEN_Y, 0),
      colorA: hotGrad,
      colorB: coolGrad,
      count: 110,
      speed: 0.85,
      size: 1.8,
      spread: 0.1,
    });

    for (let l = 0; l < this.nLayers; l++) {
      const y = this.layerY[l];
      const grads = rec.layer_grads[l];
      const util = rec.expert_utilization[l] || [];
      const gNorm = grads ? grads.attn_grad_norm + grads.moe_grad_norm : 0.5;
      const tLayer = (l + 1) / (this.nLayers + 1);
      const lCol = getThermalColor(tLayer);
      const targets = this.layerNodeTargets[l];

      if (targets) {
        targets.shelfBoost = Math.min(1.0, 0.3 + gNorm * 0.45);
      }

      const lensEl = this.lensLabels[l].element;
      lensEl.textContent = `∇L ${gNorm.toFixed(2)}`;
      lensEl.style.color = '#f472b6';
      lensEl.dataset.baseOpacity = '0.95';

      for (let h = 0; h < this.nHeads; h++) {
        const hp = this.getHeadPosition(l, h);
        streams.push({
          key: `train:attn:${l}:${h}`,
          p0: new THREE.Vector3(0, y, 0),
          p1: new THREE.Vector3(-2.15, y, hp.z * 0.4),
          p2: hp,
          colorA: hotGrad,
          colorB: coolGrad,
          count: 8,
          speed: 0.9,
          size: 1.3,
          spread: 0.02,
        });
      }

      for (let e = 0; e < this.nExperts; e++) {
        const ez = -1.75 + (this.nExperts > 1 ? (e / (this.nExperts - 1)) * 3.5 : 0);
        const ex = 5.25;
        const u = util[e] ?? 0.25;
        const lblEl = this.expertLabels[l][e].element;

        if (targets) {
          targets.expertColors[e].copy(lCol);
          targets.expertIntensities[e] = 0.5 + u * 2.2;
          targets.expertScales[e] = 0.7 + u * 1.4;
        }

        lblEl.textContent = `E${e + 1} ${formatProb(u)}`;
        lblEl.style.color = `#${lCol.getHexString()}`;
        lblEl.dataset.baseOpacity = '0.95';

        streams.push({
          key: `train:moe:${l}:${e}`,
          p0: new THREE.Vector3(0, y, 0),
          p1: new THREE.Vector3(2.8, y + 0.15, ez * 0.5),
          p2: new THREE.Vector3(ex, y, ez),
          colorA: hotGrad,
          colorB: lCol,
          count: Math.max(8, Math.round(u * 50)),
          speed: 0.85,
          size: 1.35,
          spread: 0.03,
        });
      }
    }

    this.buildBezierStreamParticles(streams);
  }

  public selectAndFocus(
    element: InspectedElement,
    focusPos?: THREE.Vector3,
    boxSize?: THREE.Vector3,
    boxEuler?: THREE.Euler,
  ): void {
    if (focusPos) {
      this.desiredTarget.copy(focusPos);
      this.isAnimatingTarget = true;
      this.selectionBox.position.copy(focusPos);
      if (boxSize) {
        this.selectionBox.scale.copy(boxSize);
      } else {
        this.selectionBox.scale.set(0.56, 0.62, 0.56);
      }
      if (boxEuler) {
        this.selectionBox.rotation.copy(boxEuler);
      } else {
        this.selectionBox.rotation.set(0, 0, 0);
      }
      this.selectionBox.visible = true;
      this.hasActiveSelection = true;
      (this.selectionBox.material as THREE.LineBasicMaterial).opacity = 0.88;
    }
    this.onSelectCallback(element);
  }

  public clearSelection(notify = false): void {
    this.hasActiveSelection = false;
    this.selectionBox.visible = false;
    (this.selectionBox.material as THREE.LineBasicMaterial).opacity = 0;
    if (notify) {
      this.onSelectCallback(null);
    }
  }

  public resetCamera(): void {
    this.userHasMovedCamera = false;
    this.frameCameraForCurrentState();
    this.clearSelection(true);
  }

  private setupInteraction(): void {
    let downX = 0;
    let downY = 0;
    this.renderer.domElement.addEventListener('pointerdown', (e) => {
      downX = e.clientX;
      downY = e.clientY;
    });
    this.renderer.domElement.addEventListener('pointerup', (e) => {
      if (e.button !== 0) return;
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 6) return;
      const rect = this.renderer.domElement.getBoundingClientRect();
      this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

      this.raycaster.setFromCamera(this.pointer, this.camera);
      const visibleClickables = Array.from(this.clickableMap.keys()).filter((obj) =>
        isObjectChainVisible(obj),
      );
      const hits = this.raycaster.intersectObjects(visibleClickables, false);
      if (hits.length > 0) {
        const meta = this.clickableMap.get(hits[0].object);
        if (meta) this.selectAndFocus(meta.element, meta.focusPos, meta.boxSize, meta.boxEuler);
      } else {
        this.clearSelection(true);
      }
    });
    window.addEventListener('resize', () => this.handleResize());
  }

  public handleResize(): void {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    if (w <= 0 || h <= 0) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.css3dRenderer.setSize(w, h);
    this.labelRenderer.setSize(w, h);
  }

  private applyDetailGroupCollapse(
    group: THREE.Group,
    baseVisible: boolean,
    collapseT: number,
    fade: number,
  ): void {
    const show = baseVisible && fade > 0.008;
    group.visible = show;
    if (!show) return;
    const s = 1 - 0.58 * collapseT;
    group.scale.setScalar(s);
    group.position.set(0, 1.65 * (1 - s) - collapseT * 1.4, 0);
    group.traverse((obj) => {
      if (obj instanceof LabelObject) {
        const baseOp = parseFloat(obj.element.dataset.baseOpacity || '1');
        obj.element.style.opacity = (baseOp * fade).toFixed(3);
        obj.element.style.pointerEvents = fade > 0.35 ? 'auto' : 'none';
      } else if (obj instanceof THREE.Line || obj instanceof THREE.Mesh) {
        const mat = obj.material;
        if (mat instanceof THREE.ShaderMaterial && mat.uniforms.uFade) {
          mat.uniforms.uFade.value = fade;
        } else if (
          (mat instanceof THREE.MeshBasicMaterial || mat instanceof THREE.LineBasicMaterial) &&
          mat.visible
        ) {
          if (mat.userData.baseOpacity === undefined) {
            mat.userData.baseOpacity = mat.opacity;
          }
          mat.transparent = true;
          mat.opacity = (mat.userData.baseOpacity as number) * fade;
        }
      }
    });
  }

  private animate = (): void => {
    requestAnimationFrame(this.animate);
    const t = this.clock.getElapsedTime();
    const dt = Math.min(0.05, Math.max(0.001, t - this.lastAnimTime));
    this.lastAnimTime = t;

    const kReveal = 1 - Math.exp(-5.4 * dt);
    const kCollapse = 1 - Math.exp(-6.2 * dt);
    const kNode = 1 - Math.exp(-8.5 * dt);
    const camRate = this.phase === 'prefill' && !this.towerBuilt ? 2.3 : 4.8;
    const kCam = 1 - Math.exp(-camRate * dt);

    // 1. Drive Prefill Animation:
    //    - First prompt: cascade L1 -> LN -> LM Head growth smoothly during GPU prefill wait
    //    - Subsequent turns: sweep a luminous prefill wave up the already-built tower!
    if (this.phase === 'prefill') {
      const elapsed = t - this.prefillStartTime;
      if (!this.towerBuilt) {
        const stepDelay = 0.28;
        const reached = Math.floor(elapsed / stepDelay);
        for (let l = 0; l < this.nLayers; l++) {
          this.layerTargetReveal[l] = reached >= l ? 1 : 0;
        }
        this.summitTargetReveal = reached >= this.nLayers ? 1 : 0;
        const clampedCascade = Math.min(this.nLayers, reached);
        if (clampedCascade !== this.prefillLastCascadeIdx) {
          this.prefillLastCascadeIdx = clampedCascade;
          this.pushPrefillStreams(clampedCascade, clampedCascade);
        }
        if (this.answerPendingReveal && this.summitReveal > 0.35) {
          this.answerTargetReveal = 1;
          this.answerPendingReveal = false;
        }
      } else if (this.prefillWaveActive) {
        const waveCycle = (elapsed / 1.35) % 1.0;
        const wavePos = waveCycle * (this.nLayers + 0.5);
        const waveBucket = Math.min(this.nLayers - 1, Math.floor(wavePos));
        if (waveBucket !== this.prefillLastWaveBucket) {
          this.prefillLastWaveBucket = waveBucket;
          this.pushPrefillStreams(this.nLayers, waveBucket);
        }
        for (let l = 0; l < this.nLayers; l++) {
          const dist = l - wavePos;
          const bell = Math.exp(-(dist * dist) / 0.85);
          const targets = this.layerNodeTargets[l];
          if (targets) {
            targets.shelfBoost = 0.22 + bell * 0.88;
            targets.resIntensity = 0.48 + bell * 1.15;
            targets.routerIntensity = 0.45 + bell * 1.05;
            for (let h = 0; h < targets.headIntensities.length; h++) {
              targets.headIntensities[h] = 0.35 + bell * 0.95;
            }
          }
        }
      }
    }

    // 2. Smoothly integrate collapseT, summitReveal, answerReveal, and per-layer reveal
    const targetCollapse = this.isCollapsed ? 1 : 0;
    this.collapseT += (targetCollapse - this.collapseT) * kCollapse;
    if (Math.abs(targetCollapse - this.collapseT) < 0.0008) this.collapseT = targetCollapse;

    this.summitReveal += (this.summitTargetReveal - this.summitReveal) * kReveal;
    this.answerReveal += (this.answerTargetReveal - this.answerReveal) * kReveal;

    const collapseLayerFade = 1 - smoothstep01(0.0, 0.72, this.collapseT);
    const collapseDetailFade = 1 - smoothstep01(0.0, 0.52, this.collapseT);
    const collapseEase = easeInOutCubic(this.collapseT);

    // Grow active flow lines smoothly from 0 -> 1
    for (let i = this.growingFlowMats.length - 1; i >= 0; i--) {
      const item = this.growingFlowMats[i];
      const nextP = Math.min(1.0, item.mat.uniforms.uDrawProgress.value + dt * item.speed);
      item.mat.uniforms.uDrawProgress.value = nextP;
      if (nextP >= 0.999) {
        this.growingFlowMats.splice(i, 1);
      }
    }

    // Update shader time uniforms
    for (let i = 0; i < this.shaderMaterials.length; i++) {
      this.shaderMaterials[i].uniforms.uTime.value = t;
    }

    // 3. Per-layer growth, collapse compression, shader fade, and smooth node lerping
    let maxRevealProgress = 0;
    for (let l = 0; l < this.nLayers; l++) {
      this.layerReveal[l] += (this.layerTargetReveal[l] - this.layerReveal[l]) * kReveal;
      const rev = this.layerReveal[l];
      const revEase = easeOutCubic(rev);
      if (rev > 0.01) {
        maxRevealProgress = Math.max(maxRevealProgress, ((l + revEase) / Math.max(1, this.nLayers)) * 0.92);
      }

      const layerFade = revEase * collapseLayerFade;
      const grp = this.layerGroups[l];
      if (grp) {
        grp.visible = layerFade > 0.006;
        if (grp.visible) {
          const y = this.layerY[l];
          const s = (0.82 + 0.18 * revEase) * (1 - 0.66 * collapseEase);
          const deltaY = -(1 - revEase) * 1.15 - collapseEase * (y - 1.65);
          grp.scale.setScalar(s);
          grp.position.set(0, y * (1 - s) + deltaY, 0);
        }
      }

      const mats = this.layerShaderMats[l];
      if (mats) {
        for (let m = 0; m < mats.length; m++) {
          if (mats[m].uniforms.uFade) mats[m].uniforms.uFade.value = layerFade;
        }
      }
      const lbls = this.layerLabelObjs[l];
      if (lbls) {
        const showLbls = this.vis.labels && layerFade > 0.03;
        for (let j = 0; j < lbls.length; j++) {
          const el = lbls[j].element;
          const baseOp = parseFloat(el.dataset.baseOpacity || '0.9');
          el.style.opacity = showLbls ? (baseOp * layerFade).toFixed(3) : '0';
          el.style.pointerEvents = showLbls && layerFade > 0.35 ? 'auto' : 'none';
        }
      }

      // Smoothly interpolate node intensities, colors & scales (eliminates snappy visual jumps!)
      const targets = this.layerNodeTargets[l];
      if (targets && layerFade > 0.006) {
        if (this.shelfMaterials[l]) {
          const curB = this.shelfMaterials[l].uniforms.uActiveBoost.value;
          this.shelfMaterials[l].uniforms.uActiveBoost.value = curB + (targets.shelfBoost - curB) * kNode;
        }
        const resMat = this.residualNodes[l]?.material as THREE.ShaderMaterial | undefined;
        if (resMat) {
          resMat.uniforms.uColor.value.lerp(targets.resColor, kNode);
          resMat.uniforms.uIntensity.value += (targets.resIntensity - resMat.uniforms.uIntensity.value) * kNode;
        }
        const routerMat = this.routerMeshes[l]?.material as THREE.ShaderMaterial | undefined;
        if (routerMat) {
          routerMat.uniforms.uColor.value.lerp(targets.routerColor, kNode);
          routerMat.uniforms.uIntensity.value += (targets.routerIntensity - routerMat.uniforms.uIntensity.value) * kNode;
        }
        const hRow = this.attnHeadMeshes[l];
        if (hRow) {
          for (let h = 0; h < hRow.length; h++) {
            const hMat = hRow[h].material as THREE.ShaderMaterial;
            hMat.uniforms.uColor.value.lerp(targets.headColors[h], kNode);
            hMat.uniforms.uIntensity.value += (targets.headIntensities[h] - hMat.uniforms.uIntensity.value) * kNode;
          }
        }
        const eRow = this.expertCoreMeshes[l];
        if (eRow) {
          for (let e = 0; e < eRow.length; e++) {
            const eMat = eRow[e].material as THREE.ShaderMaterial;
            eMat.uniforms.uColor.value.lerp(targets.expertColors[e], kNode);
            eMat.uniforms.uIntensity.value += (targets.expertIntensities[e] - eMat.uniforms.uIntensity.value) * kNode;
            const curS = eRow[e].scale.x;
            eRow[e].scale.setScalar(curS + (targets.expertScales[e] - curS) * kNode);
          }
        }
      }
    }

    // 4. Residual Spine smooth draw & fade
    if (this.summitReveal > 0.05) {
      maxRevealProgress = Math.max(maxRevealProgress, 0.92 + 0.08 * easeOutCubic(this.summitReveal));
    }
    this.spineDrawProgress += (maxRevealProgress - this.spineDrawProgress) * kReveal;
    if (this.spineMaterial) {
      const spineFade = smoothstep01(0.0, 0.14, this.spineDrawProgress) * collapseLayerFade;
      this.spineMaterial.uniforms.uDrawProgress.value = this.spineDrawProgress;
      this.spineMaterial.uniforms.uFade.value = spineFade;
      this.scaffoldResidualGroup.visible = this.vis.residual && spineFade > 0.008;
    }

    // Floor grid gently brightens as the tower comes alive
    if (this.gridMesh) {
      const targetGridOp =
        this.phase === 'idle' ? 0.22 : this.isCollapsed ? 0.34 : 0.3 + 0.42 * maxRevealProgress;
      const gm = this.gridMesh.material as THREE.Material;
      gm.opacity += (targetGridOp - gm.opacity) * kReveal;
    }

    // 5. Summit LM Head smooth reveal & collapse
    const summitFade = easeOutCubic(this.summitReveal) * collapseLayerFade;
    this.scaffoldSummitGroup.visible = this.vis.summit && summitFade > 0.008;
    if (this.scaffoldSummitGroup.visible) {
      const s = (0.78 + 0.22 * easeOutCubic(this.summitReveal)) * (1 - 0.62 * collapseEase);
      const dy = -(1 - easeOutCubic(this.summitReveal)) * 0.9 - collapseEase * (this.lmHeadPos.y - 1.65);
      this.scaffoldSummitGroup.scale.setScalar(s);
      this.scaffoldSummitGroup.position.set(0, this.lmHeadPos.y * (1 - s) + dy, 0);
    }
    for (let i = 0; i < this.summitShaderMats.length; i++) {
      this.summitShaderMats[i].uniforms.uFade.value = summitFade;
    }
    for (let i = 0; i < this.summitLabelObjs.length; i++) {
      const el = this.summitLabelObjs[i].element;
      const baseOp = parseFloat(el.dataset.baseOpacity || '0.92');
      el.style.opacity = this.vis.labels && summitFade > 0.03 ? (baseOp * summitFade).toFixed(3) : '0';
    }

    // 6. 3D Answer Platform smooth emergence & smooth vertical glide on collapse/expand!
    const ansEase = easeOutCubic(this.answerReveal);
    const showAns = this.vis.promptAnswer && (this.hasAnswerVisible || this.answerReveal > 0.015) && ansEase > 0.008;
    this.answer3DObj.visible = showAns;
    this.answerPlateMesh.visible = showAns;
    if (showAns) {
      const expandedY = this.summitY + 3.45;
      const collapsedY = 3.15;
      const ansY = expandedY + (collapsedY - expandedY) * collapseEase - (1 - ansEase) * 0.9;
      const ansZ = 0 + (1.85 - 0) * collapseEase;
      this.answerPlateMesh.position.set(0, ansY, ansZ);
      this.answer3DObj.position.set(0, ansY + 0.03, ansZ);
      (this.answerPlateMesh.material as THREE.ShaderMaterial).uniforms.uFade.value = ansEase;
      this.answerNodeDiv.style.opacity = ansEase.toFixed(3);
    }

    // 7. Compact Prompt <-> Answer Bridge Capsule (smoothly reveals when collapsed!)
    const bridgeAlpha = smoothstep01(0.28, 0.96, this.collapseT) * (this.hasBuiltTower() ? 1 : 0);
    this.compactBridgeGroup.visible = bridgeAlpha > 0.008;
    if (this.compactBridgeLineMat) {
      this.compactBridgeLineMat.uniforms.uFade.value = bridgeAlpha;
    }
    if (this.compactBridgeCoreMat && this.compactBridgeCoreMesh) {
      this.compactBridgeCoreMat.uniforms.uFade.value = bridgeAlpha;
      this.compactBridgeCoreMesh.rotation.y = t * 0.95;
      this.compactBridgeCoreMesh.scale.setScalar(0.65 + 0.35 * bridgeAlpha);
    }
    if (this.compactBridgeLabel) {
      this.compactBridgeLabel.element.style.opacity = bridgeAlpha.toFixed(3);
      this.compactBridgeLabel.element.style.pointerEvents = bridgeAlpha > 0.4 ? 'auto' : 'none';
    }

    // 8. Auxiliary Detail Groups smooth collapse compression & fade
    const towerActiveFade =
      (this.phase === 'active' ? 1 : smoothstep01(0.0, 0.4, maxRevealProgress)) * collapseDetailFade;
    this.applyDetailGroupCollapse(this.attnLinesGroup, this.vis.attention, collapseEase, towerActiveFade);
    this.applyDetailGroupCollapse(this.moeLinesGroup, this.vis.moe, collapseEase, towerActiveFade);
    this.applyDetailGroupCollapse(this.dynamicLinesGroup, true, collapseEase, towerActiveFade);
    this.applyDetailGroupCollapse(this.summitGroup, this.vis.summit, collapseEase, summitFade);
    this.applyDetailGroupCollapse(this.ropeGroup, this.vis.rope, collapseEase, towerActiveFade);
    this.applyDetailGroupCollapse(this.gqaGroup, this.vis.gqa, collapseEase, towerActiveFade);
    this.applyDetailGroupCollapse(this.attnMatrixGroup, this.vis.attnMatrix, collapseEase, towerActiveFade);
    this.applyDetailGroupCollapse(this.expertAtlasGroup, this.vis.expertAtlas, collapseEase, towerActiveFade);
    this.applyDetailGroupCollapse(
      this.samplingPlaneGroup,
      this.vis.samplingPlane && this.vis.summit,
      collapseEase,
      summitFade,
    );
    this.applyDetailGroupCollapse(this.attributionGroup, this.vis.attribution, collapseEase, towerActiveFade);
    this.applyDetailGroupCollapse(this.loopCoreGroup, this.vis.loopCore, collapseEase, towerActiveFade);
    this.applyDetailGroupCollapse(this.memoryGroup, this.vis.memory, collapseEase, collapseDetailFade);
    this.applyDetailGroupCollapse(this.memoryLinesGroup, this.vis.memory, collapseEase, towerActiveFade);
    this.applyDetailGroupCollapse(this.ragGroup, this.vis.rag, collapseEase, collapseDetailFade);
    this.applyDetailGroupCollapse(this.ragLinesGroup, this.vis.rag, collapseEase, towerActiveFade);

    // 8b. Update Continuous Morphing Flow Lines (smoothly bend without ever resetting across tokens!)
    const updateFlowGroup = (
      mgr: PersistentFlowLines,
      grp: THREE.Group,
      baseVisible: boolean,
      fade: number,
    ) => {
      const show = baseVisible && fade > 0.008;
      grp.visible = show;
      const s = 1 - 0.58 * collapseEase;
      grp.scale.setScalar(s);
      grp.position.set(0, 1.65 * (1 - s) - collapseEase * 1.4, 0);
      mgr.update(dt, t, show ? fade : 0);
    };
    updateFlowGroup(this.attnFlowLines, this.attnFlowGroup, this.vis.attention, towerActiveFade);
    updateFlowGroup(this.moeFlowLines, this.moeFlowGroup, this.vis.moe, towerActiveFade);
    updateFlowGroup(this.dynamicFlowLines, this.dynamicFlowGroup, true, towerActiveFade);
    updateFlowGroup(this.memoryFlowLines, this.memoryFlowGroup, this.vis.memory, towerActiveFade);
    updateFlowGroup(this.ragFlowLines, this.ragFlowGroup, this.vis.rag, towerActiveFade);
    updateFlowGroup(this.summitFlowLines, this.summitFlowGroup, this.vis.summit, summitFade);
    updateFlowGroup(this.loopFlowLines, this.loopFlowGroup, this.vis.loopCore, towerActiveFade);

    // 8c. Update 3D Vision Encoder & Multimodal Projector stage + 3D Multi-Agent Orbit
    this.visionStage.update(dt, t, this.phase, this.layerY, this.lastActiveTokenPos, collapseDetailFade);
    this.agentOrbit.update(
      dt,
      t,
      this.lmHeadPos,
      this.lastActiveTokenPos,
      this.vis.agents,
      collapseDetailFade,
    );
    const agStreams = this.agentOrbit.getParticleStreams();
    const agSig = `${agStreams.length}:${this.agentOrbit.getState().activeRole}:${this.agentOrbit.getState().phase}:${this.agentOrbit.getState().activeTool || ''}:${this.agentOrbit.getState().handoffStamp}`;
    if (agSig !== this.lastAgentStreamSig) {
      this.lastAgentStreamSig = agSig;
      this.syncPoolWithBridgeStreams();
    }

    // 9. Ambient dust softly breathes in as scene awakens
    if (this.dustMaterial) {
      this.dustMaterial.uniforms.uTime.value = t;
      const dustTarget = this.phase === 'idle' ? 0.24 : this.isCollapsed ? 0.42 : 0.95;
      this.dustMaterial.uniforms.uFade.value += (dustTarget - this.dustMaterial.uniforms.uFade.value) * kReveal;
    }

    (this.signalOrb.material as THREE.ShaderMaterial).uniforms.uTime.value = t;
    (this.promptPlateMesh.material as THREE.ShaderMaterial).uniforms.uTime.value = t;
    (this.answerPlateMesh.material as THREE.ShaderMaterial).uniforms.uTime.value = t;

    this.routerMeshes.forEach((rm, idx) => {
      rm.rotation.y = t * (this.slowMotion ? 0.25 : 0.75) + idx * 0.6;
      rm.rotation.x = Math.sin(t * 0.5 + idx) * 0.2;
    });

    this.signalHalo.scale.setScalar(1.0 + Math.sin(t * 4.0) * 0.16);
    if (this.hasActiveSelection && this.selectionBox.visible) {
      (this.selectionBox.material as THREE.LineBasicMaterial).opacity = 0.68 + Math.sin(t * 3.4) * 0.24;
    }

    // 10. Update Persistent Smooth Token Runway & Persistent GPU Particle Pool
    this.tokenRunway.update(dt, this.collapseT, this.vis.labels);
    const slowFactor = this.slowMotion ? 0.26 : 1.0;
    const particleGlobalFade = this.vis.particles ? 1.0 : 0.0;
    this.particlePool.update(dt, slowFactor, this.collapseT, 1.65, particleGlobalFade);

    // 11. Silky Auto-Frame Camera & Target Gliding
    if (this.isAnimatingTarget) {
      this.controls.target.lerp(this.desiredTarget, kCam);
      if (this.controls.target.distanceTo(this.desiredTarget) < 0.025) {
        this.controls.target.copy(this.desiredTarget);
        this.isAnimatingTarget = false;
      }
    }
    if (this.isAnimatingCamera) {
      this.camera.position.lerp(this.desiredCamPos, kCam);
      if (this.camera.position.distanceTo(this.desiredCamPos) < 0.04) {
        this.camera.position.copy(this.desiredCamPos);
        this.isAnimatingCamera = false;
      }
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.css3dRenderer.render(this.scene, this.camera);
    this.labelRenderer.render(this.scene, this.camera);
  };
}

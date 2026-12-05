import * as THREE from 'three';
import { CSS2DObject as LabelObject } from 'three/examples/jsm/renderers/CSS2DRenderer.js';
import type {
  AgentRole,
  AgentSceneState,
  AgentToolNodeKind,
  InspectedElement,
} from '../types';
import { PersistentFlowLines, type FlowLineSpec } from './PersistentFlowLines';
import type { BezierStreamSpec } from './ParticlePool';

export interface AgentOrbitCallbacks {
  onRegisterClickable: (
    obj: THREE.Object3D,
    el: InspectedElement,
    focusPos: THREE.Vector3,
    boxSize?: THREE.Vector3,
  ) => void;
  onUnregisterClickable: (obj: THREE.Object3D) => void;
}

interface CapsuleRig {
  role: AgentRole;
  group: THREE.Group;
  coreMesh: THREE.Mesh;
  coreMat: THREE.MeshBasicMaterial;
  ringMesh: THREE.Mesh;
  ringMat: THREE.MeshBasicMaterial;
  wireMat: THREE.LineBasicMaterial;
  kvBars: Array<{ mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial }>;
  labelObj: LabelObject;
  anchor: THREE.Vector3;
  dockTarget: THREE.Vector3;
  baseColor: THREE.Color;
}

interface ToolNodeRig {
  kind: AgentToolNodeKind;
  group: THREE.Group;
  coreMesh: THREE.Mesh;
  coreMat: THREE.MeshBasicMaterial;
  ringMesh: THREE.Mesh;
  ringMat: THREE.MeshBasicMaterial;
  labelObj: LabelObject;
  anchor: THREE.Vector3;
  baseColor: THREE.Color;
  defaultLabel: string;
}

const PHASE_COLORS: Record<string, number> = {
  idle: 0x475569,
  plan: 0x38bdf8,
  coding: 0x0ea5e9,
  tool_call: 0xfbbf24,
  executing: 0xf97316,
  observing: 0x34d399,
  reviewing: 0xc084fc,
  revise: 0xfb7185,
  approved: 0x10b981,
};

const PHASE_LABELS: Record<string, string> = {
  idle: 'ОЖИДАНИЕ',
  plan: 'ПЛАН / МЫШЛЕНИЕ',
  coding: 'ГЕНЕРАЦИЯ КОДА',
  tool_call: 'ВЫЗОВ ИНСТРУМЕНТА',
  executing: 'ВЫПОЛНЕНИЕ В СРЕДЕ',
  observing: 'НАБЛЮДЕНИЕ → KV',
  reviewing: 'РЕВЬЮ + VISION',
  revise: 'ДОРАБОТКА (REVISE)',
  approved: 'ОДОБРЕНО (APPROVE)',
};

/**
 * 3D Multi-Agent Orchestration & Tool-Use Feedback Orbit (`AgentOrbit3D`).
 *
 * Scientifically accurate visualization for single-GPU local inference:
 * - One shared central LLM Weight Tower (L1..L6)
 * - Two orbital Agent Capsules (`КОДЕР` left-upper, `РЕВЬЮЕР` right-upper), each carrying
 *   its own isolated KV-Cache column & role persona that docks into the shared tower when active
 * - An inter-agent Message Bus bridge arching across the top for `КОДЕР ⇄ РЕВЬЮЕР` handoffs
 * - Four physical 3D Tool Dock modules (`Файлы`, `Редактор`, `Песочница`, `Vision`) connected by
 *   a closed cybernetic loop: `LM Head → Active Tool → Token Runway / Active Agent KV`
 * - A base Phase Halo Ring indicating live agent state (`PLAN / ACT / EXEC / OBSERVE / REVIEW / DONE`).
 */
export class AgentOrbit3D {
  public readonly rootGroup = new THREE.Group();
  private readonly capsulesGroup = new THREE.Group();
  private readonly toolsGroup = new THREE.Group();
  private readonly haloGroup = new THREE.Group();
  private readonly flowGroup = new THREE.Group();
  private readonly flowLines: PersistentFlowLines;
  private readonly callbacks: AgentOrbitCallbacks;

  private readonly capsules: Record<AgentRole, CapsuleRig>;
  private readonly toolNodes: Record<AgentToolNodeKind, ToolNodeRig>;
  private readonly clickTargets: THREE.Object3D[] = [];
  private readonly allLabels: LabelObject[] = [];

  private phaseRingMesh!: THREE.Mesh;
  private phaseRingMat!: THREE.MeshBasicMaterial;
  private phaseRingLabel!: LabelObject;
  private handoffOrb!: THREE.Mesh;
  private handoffOrbMat!: THREE.MeshBasicMaterial;
  private handoffLabel!: LabelObject;
  private handoffProgress = 1.0;

  private state: AgentSceneState = {
    visible: false,
    multiAgent: true,
    activeRole: 'coder',
    phase: 'idle',
    activeTool: null,
    toolDirection: 'idle',
    toolStatusOk: true,
    handoffFrom: null,
    handoffTo: null,
    handoffLabel: '',
    handoffStamp: 0,
    visionPulseStamp: 0,
    agents: {
      coder: {
        role: 'coder',
        title: 'КОДЕР',
        status: 'Ожидание',
        kvTokens: 0,
        kvMb: 0,
        turns: 0,
        toolCalls: 0,
        lastAction: 'Готов к задаче',
      },
      reviewer: {
        role: 'reviewer',
        title: 'РЕВЬЮЕР',
        status: 'Ожидание',
        kvTokens: 0,
        kvMb: 0,
        turns: 0,
        toolCalls: 0,
        lastAction: 'Ожидает код на ревью',
      },
    },
  };

  private lastHandoffStamp = 0;
  private appearFade = 0;
  private latestParticleSpecs: BezierStreamSpec[] = [];
  private labelsVisible = true;

  // Harmonized world coordinates (Tower x in [-7.7, +7.7], Vision left-low at (-10.35, 2.45, 2.65))
  private readonly visionPlateAnchor = new THREE.Vector3(-10.1, 2.5, 2.65);

  constructor(parentScene: THREE.Scene, callbacks: AgentOrbitCallbacks) {
    this.callbacks = callbacks;
    this.rootGroup.name = 'AgentOrbit3D';
    this.rootGroup.visible = false;

    this.rootGroup.add(this.haloGroup);
    this.rootGroup.add(this.capsulesGroup);
    this.rootGroup.add(this.toolsGroup);
    this.rootGroup.add(this.flowGroup);

    this.flowLines = new PersistentFlowLines(this.flowGroup);

    this.buildPhaseHalo();
    this.buildHandoffOrb();

    this.capsules = {
      coder: this.buildAgentCapsule(
        'coder',
        '⚡ КОДЕР',
        new THREE.Vector3(-11.1, 9.5, 1.4),
        new THREE.Vector3(-4.4, 8.2, 0.0),
        0x38bdf8,
      ),
      reviewer: this.buildAgentCapsule(
        'reviewer',
        '👁 РЕВЬЮЕР',
        new THREE.Vector3(11.1, 9.5, 1.4),
        new THREE.Vector3(4.4, 8.2, 0.0),
        0xc084fc,
      ),
    };

    this.toolNodes = {
      files: this.buildToolNode('files', '📖 Файлы', 'read / search', new THREE.Vector3(9.6, 5.5, 2.9), 0x38bdf8),
      editor: this.buildToolNode('editor', '✦ Редактор', 'edit / create', new THREE.Vector3(11.35, 3.9, 3.45), 0x34d399),
      sandbox: this.buildToolNode('sandbox', '▶ Песочница', 'run / test', new THREE.Vector3(11.35, 2.1, 3.45), 0xf59e0b),
      vision: this.buildToolNode('vision', '👁 Vision', 'скриншот превью', new THREE.Vector3(9.6, 0.65, 2.9), 0xa78bfa),
    };

    parentScene.add(this.rootGroup);
  }

  private buildPhaseHalo(): void {
    const ringGeo = new THREE.RingGeometry(8.55, 8.85, 72);
    ringGeo.rotateX(-Math.PI / 2);
    this.phaseRingMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.22,
      side: THREE.DoubleSide,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.phaseRingMesh = new THREE.Mesh(ringGeo, this.phaseRingMat);
    this.phaseRingMesh.position.set(0, 0.04, 0.2);
    this.haloGroup.add(this.phaseRingMesh);

    const outerTickGeo = new THREE.RingGeometry(9.05, 9.1, 72);
    outerTickGeo.rotateX(-Math.PI / 2);
    const outerTick = new THREE.Mesh(
      outerTickGeo,
      new THREE.MeshBasicMaterial({
        color: 0x64748b,
        transparent: true,
        opacity: 0.16,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    );
    outerTick.position.set(0, 0.03, 0.2);
    this.haloGroup.add(outerTick);

    const div = document.createElement('div');
    div.className = 'scene-agent-phase-badge';
    div.innerHTML = `<span class="sap-dot"></span><span class="sap-text">АГЕНТ · ОЖИДАНИЕ</span>`;
    this.phaseRingLabel = new LabelObject(div);
    this.phaseRingLabel.position.set(0, 0.25, 9.15);
    this.haloGroup.add(this.phaseRingLabel);
    this.allLabels.push(this.phaseRingLabel);
  }

  private buildHandoffOrb(): void {
    const geo = new THREE.SphereGeometry(0.28, 16, 16);
    this.handoffOrbMat = new THREE.MeshBasicMaterial({
      color: 0xfbbf24,
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.handoffOrb = new THREE.Mesh(geo, this.handoffOrbMat);
    this.handoffOrb.visible = false;
    this.rootGroup.add(this.handoffOrb);

    const div = document.createElement('div');
    div.className = 'scene-handoff-pill';
    div.textContent = '';
    this.handoffLabel = new LabelObject(div);
    this.handoffLabel.visible = false;
    this.handoffOrb.add(this.handoffLabel);
    this.allLabels.push(this.handoffLabel);
  }

  private buildAgentCapsule(
    role: AgentRole,
    title: string,
    anchor: THREE.Vector3,
    dockTarget: THREE.Vector3,
    colorHex: number,
  ): CapsuleRig {
    const group = new THREE.Group();
    group.position.copy(anchor);
    const baseColor = new THREE.Color(colorHex);

    // Sleek octagonal glass pod enclosure
    const podGeo = new THREE.CylinderGeometry(1.12, 1.12, 2.85, 8, 1, true);
    const wireGeo = new THREE.EdgesGeometry(podGeo);
    const wireMat = new THREE.LineBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity: 0.45,
    });
    const wire = new THREE.LineSegments(wireGeo, wireMat);
    group.add(wire);

    const shellMat = new THREE.MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity: 0.08,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    group.add(new THREE.Mesh(podGeo, shellMat));

    // Inner glowing neural diamond core
    const coreGeo = new THREE.OctahedronGeometry(0.56, 0);
    const coreMat = new THREE.MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity: 0.85,
    });
    const coreMesh = new THREE.Mesh(coreGeo, coreMat);
    coreMesh.position.y = 0.28;
    group.add(coreMesh);

    // Orbiting equatorial halo ring
    const ringGeo = new THREE.TorusGeometry(0.92, 0.04, 10, 40);
    ringGeo.rotateX(Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity: 0.7,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const ringMesh = new THREE.Mesh(ringGeo, ringMat);
    ringMesh.position.y = 0.28;
    group.add(ringMesh);

    // Dedicated isolated KV-Cache bar column right next to the capsule (6 growing slots)
    const kvSide = role === 'coder' ? -1.65 : 1.65;
    const kvBars: Array<{ mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial }> = [];
    for (let i = 0; i < 6; i++) {
      const bGeo = new THREE.BoxGeometry(0.42, 0.24, 0.42);
      const bMat = new THREE.MeshBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity: 0.16,
      });
      const bMesh = new THREE.Mesh(bGeo, bMat);
      bMesh.position.set(kvSide, -1.05 + i * 0.38, 0);
      group.add(bMesh);
      kvBars.push({ mesh: bMesh, mat: bMat });
    }

    // Invisible raycast hit volume
    const hitGeo = new THREE.BoxGeometry(3.2, 3.3, 2.4);
    const hitMesh = new THREE.Mesh(
      hitGeo,
      new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false }),
    );
    group.add(hitMesh);

    const el: InspectedElement = {
      kind: 'agent_capsule',
      agentRole: role,
      label: role === 'coder' ? 'Агент · Кодер (изолированный KV-Cache)' : 'Агент · Ревьюер (QA + Vision)',
    };
    this.callbacks.onRegisterClickable(hitMesh, el, anchor.clone(), new THREE.Vector3(3.1, 3.2, 2.3));
    this.clickTargets.push(hitMesh);

    // Floating HUD badge above the capsule
    const div = document.createElement('div');
    div.className = `scene-agent-pod-label role-${role}`;
    div.innerHTML = `
      <div class="sap-pod-title">${title}</div>
      <div class="sap-pod-sub">Ожидание · KV 0 ток.</div>
    `;
    const labelObj = new LabelObject(div);
    labelObj.position.set(0, 2.05, 0);
    group.add(labelObj);
    this.allLabels.push(labelObj);

    this.capsulesGroup.add(group);
    return {
      role,
      group,
      coreMesh,
      coreMat,
      ringMesh,
      ringMat,
      wireMat,
      kvBars,
      labelObj,
      anchor: anchor.clone(),
      dockTarget: dockTarget.clone(),
      baseColor,
    };
  }

  private buildToolNode(
    kind: AgentToolNodeKind,
    title: string,
    sub: string,
    anchor: THREE.Vector3,
    colorHex: number,
  ): ToolNodeRig {
    const group = new THREE.Group();
    group.position.copy(anchor);
    const baseColor = new THREE.Color(colorHex);

    const coreGeo =
      kind === 'files'
        ? new THREE.OctahedronGeometry(0.42, 0)
        : kind === 'editor'
          ? new THREE.BoxGeometry(0.68, 0.56, 0.28)
          : kind === 'sandbox'
            ? new THREE.DodecahedronGeometry(0.44, 0)
            : new THREE.TorusGeometry(0.38, 0.11, 10, 28);

    const coreMat = new THREE.MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity: 0.72,
    });
    const coreMesh = new THREE.Mesh(coreGeo, coreMat);
    group.add(coreMesh);

    const ringGeo = new THREE.RingGeometry(0.56, 0.66, 32);
    const ringMat = new THREE.MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity: 0.34,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const ringMesh = new THREE.Mesh(ringGeo, ringMat);
    group.add(ringMesh);

    const hitMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.85, 10, 10),
      new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false }),
    );
    group.add(hitMesh);

    const el: InspectedElement = {
      kind: 'agent_tool',
      agentToolKind: kind,
      label: `Инструмент агента · ${title}`,
    };
    this.callbacks.onRegisterClickable(hitMesh, el, anchor.clone(), new THREE.Vector3(1.5, 1.5, 1.5));
    this.clickTargets.push(hitMesh);

    const div = document.createElement('div');
    div.className = `scene-tool-node-label tool-${kind}`;
    div.innerHTML = `<span class="stn-name">${title}</span><span class="stn-sub">${sub}</span>`;
    const labelObj = new LabelObject(div);
    labelObj.position.set(1.35, 0.0, 0);
    group.add(labelObj);
    this.allLabels.push(labelObj);

    this.toolsGroup.add(group);
    return {
      kind,
      group,
      coreMesh,
      coreMat,
      ringMesh,
      ringMat,
      labelObj,
      anchor: anchor.clone(),
      baseColor,
      defaultLabel: sub,
    };
  }

  public setState(next: AgentSceneState): void {
    this.state = {
      ...next,
      agents: {
        coder: { ...next.agents.coder },
        reviewer: { ...next.agents.reviewer },
      },
    };
    if (next.handoffStamp > this.lastHandoffStamp && next.handoffFrom && next.handoffTo) {
      this.lastHandoffStamp = next.handoffStamp;
      this.handoffProgress = 0.0;
    }
    this.syncLabelsText();
  }

  public getState(): AgentSceneState {
    return this.state;
  }

  public setLabelsVisible(v: boolean): void {
    this.labelsVisible = v;
    for (const l of this.allLabels) {
      if (l === this.handoffLabel) continue;
      l.visible = v && this.rootGroup.visible;
    }
  }

  public getParticleStreams(): BezierStreamSpec[] {
    return this.rootGroup.visible && this.appearFade > 0.12 ? this.latestParticleSpecs : [];
  }

  private syncLabelsText(): void {
    const s = this.state;
    // Update phase badge
    const pTxt = this.phaseRingLabel.element.querySelector('.sap-text');
    const pDot = this.phaseRingLabel.element.querySelector('.sap-dot') as HTMLElement | null;
    const roleTag = s.activeRole === 'reviewer' ? 'РЕВЬЮЕР' : 'КОДЕР';
    const phLabel = PHASE_LABELS[s.phase] || 'АКТИВЕН';
    const colHex = `#${new THREE.Color(PHASE_COLORS[s.phase] ?? 0x38bdf8).getHexString()}`;
    if (pTxt) pTxt.textContent = `${roleTag} · ${phLabel}`;
    if (pDot) {
      pDot.style.background = colHex;
      pDot.style.boxShadow = `0 0 8px ${colHex}`;
    }

    // Update each capsule HUD
    (['coder', 'reviewer'] as AgentRole[]).forEach((role) => {
      const rig = this.capsules[role];
      const st = s.agents[role];
      const isAct = s.activeRole === role && s.phase !== 'idle';
      rig.labelObj.element.classList.toggle('is-active', isAct);
      rig.labelObj.element.classList.toggle('is-dim', !isAct && s.phase !== 'idle');
      const subEl = rig.labelObj.element.querySelector('.sap-pod-sub');
      if (subEl) {
        const kvStr = st.kvTokens > 0 ? `${st.kvTokens} ток. (${st.kvMb.toFixed(1)} МБ)` : 'KV пуст';
        const vTag = st.verdict === 'APPROVE' ? ' · ✓ OK' : st.verdict === 'REVISE' ? ' · ⚠ REVISE' : '';
        subEl.textContent = `${st.status}${vTag} · ${kvStr}`;
      }
      // Show/hide reviewer capsule cleanly if multiAgent is OFF (still dim-visible when reviewer has turns)
      rig.group.visible = role === 'coder' || s.multiAgent || st.turns > 0;
    });

    // Update tool node active styles
    (['files', 'editor', 'sandbox', 'vision'] as AgentToolNodeKind[]).forEach((k) => {
      const tn = this.toolNodes[k];
      const isAct = s.activeTool === k;
      tn.labelObj.element.classList.toggle('is-active', isAct);
      tn.labelObj.element.classList.toggle('is-err', isAct && !s.toolStatusOk);
    });
  }

  public update(
    dt: number,
    t: number,
    lmHeadPos: THREE.Vector3,
    tokenAnchor: THREE.Vector3,
    globalVisible: boolean,
    collapseFade: number,
  ): void {
    const wantShow = globalVisible && this.state.visible && collapseFade > 0.05;
    const targetFade = wantShow ? collapseFade : 0;
    this.appearFade += (targetFade - this.appearFade) * Math.min(1, dt * 6.5);

    const visibleNow = this.appearFade > 0.015;
    this.rootGroup.visible = visibleNow;
    for (const l of this.allLabels) {
      if (l === this.handoffLabel) continue;
      l.visible = visibleNow && this.labelsVisible;
    }
    if (!visibleNow) {
      this.latestParticleSpecs = [];
      this.flowLines.update(dt, t, 0);
      return;
    }

    const s = this.state;
    const phaseCol = new THREE.Color(PHASE_COLORS[s.phase] ?? 0x38bdf8);

    // 1. Animate Phase Halo Ring
    this.phaseRingMat.color.lerp(phaseCol, Math.min(1, dt * 6));
    this.phaseRingMat.opacity = (s.phase === 'idle' ? 0.14 : 0.34 + 0.12 * Math.sin(t * 3.4)) * this.appearFade;
    this.phaseRingMesh.rotation.z = t * (s.phase === 'idle' ? 0.08 : 0.35);

    // 2. Animate Agent Capsules & their isolated KV-Cache columns
    (['coder', 'reviewer'] as AgentRole[]).forEach((role) => {
      const rig = this.capsules[role];
      const st = s.agents[role];
      const isAct = s.activeRole === role && s.phase !== 'idle';
      const bob = Math.sin(t * 1.4 + (role === 'coder' ? 0 : Math.PI)) * 0.14;
      rig.group.position.set(rig.anchor.x, rig.anchor.y + bob, rig.anchor.z);

      rig.coreMesh.rotation.y = t * (isAct ? 1.85 : 0.45);
      rig.coreMesh.rotation.x = Math.sin(t * 0.9) * 0.25;
      rig.ringMesh.rotation.z = t * (isAct ? 1.5 : 0.3);
      rig.coreMesh.scale.setScalar(isAct ? 1.16 + 0.08 * Math.sin(t * 5.0) : 0.86);

      rig.coreMat.opacity = (isAct ? 0.95 : 0.36) * this.appearFade;
      rig.ringMat.opacity = (isAct ? 0.88 : 0.22) * this.appearFade;
      rig.wireMat.opacity = (isAct ? 0.72 : 0.24) * this.appearFade;

      // Grow isolated KV-Cache bar column proportionally to this agent's token count (up to 6 bars)
      const fillFrac = Math.min(1, st.kvTokens / 3600);
      const litBars = st.kvTokens > 0 ? Math.max(1, Math.ceil(fillFrac * 6)) : 0;
      rig.kvBars.forEach((b, idx) => {
        const lit = idx < litBars;
        b.mat.opacity = (lit ? (isAct ? 0.85 : 0.45) : 0.09) * this.appearFade;
        const sc = lit && isAct ? 1.0 + 0.08 * Math.sin(t * 4.2 + idx * 0.6) : 1.0;
        b.mesh.scale.set(sc, 1, sc);
      });
    });

    // 3. Animate 4 Physical Tool Nodes
    (['files', 'editor', 'sandbox', 'vision'] as AgentToolNodeKind[]).forEach((k, i) => {
      const tn = this.toolNodes[k];
      const isAct = s.activeTool === k;
      tn.coreMesh.rotation.y = t * (isAct ? 2.6 : 0.5) + i * 0.9;
      tn.coreMesh.rotation.x = isAct ? t * 1.1 : 0.2;
      tn.ringMesh.rotation.z = -t * (isAct ? 2.2 : 0.35);

      const desiredCol = isAct && !s.toolStatusOk ? new THREE.Color(0xf43f5e) : tn.baseColor;
      tn.coreMat.color.lerp(desiredCol, Math.min(1, dt * 8));
      tn.ringMat.color.lerp(desiredCol, Math.min(1, dt * 8));

      const targetSc = isAct ? 1.32 + 0.12 * Math.sin(t * 6.5) : 0.92;
      tn.coreMesh.scale.setScalar(targetSc);
      tn.ringMesh.scale.setScalar(isAct ? 1.35 + 0.14 * Math.sin(t * 5.0) : 0.95);
      tn.coreMat.opacity = (isAct ? 0.98 : 0.44) * this.appearFade;
      tn.ringMat.opacity = (isAct ? 0.85 : 0.24) * this.appearFade;
    });

    // 4. Build Live Morphing Flow Lines & GPU Particle Streams
    const lineSpecs: FlowLineSpec[] = [];
    const particleSpecs: BezierStreamSpec[] = [];

    // 4a. Active Agent Capsule KV-Docking Conduit -> Central Shared Weight Tower!
    const activeCap = this.capsules[s.activeRole];
    const inactiveRole: AgentRole = s.activeRole === 'coder' ? 'reviewer' : 'coder';
    const inactiveCap = this.capsules[inactiveRole];
    const dockMidActive = activeCap.group.position
      .clone()
      .lerp(activeCap.dockTarget, 0.5)
      .add(new THREE.Vector3(0, 0.85, 0.9));

    lineSpecs.push({
      key: `agent-dock-${s.activeRole}`,
      p0: activeCap.group.position.clone(),
      p1: dockMidActive,
      p2: activeCap.dockTarget.clone(),
      colorA: activeCap.baseColor,
      colorB: phaseCol,
      baseAlpha: s.phase === 'idle' ? 0.14 : 0.42,
      pulseAlpha: s.phase === 'idle' ? 0.15 : 0.92,
      speed: s.phase === 'idle' ? 0.45 : 1.45,
      density: 2.2,
    });

    if (s.phase !== 'idle') {
      particleSpecs.push({
        p0: activeCap.group.position.clone(),
        p1: dockMidActive,
        p2: activeCap.dockTarget.clone(),
        colorA: activeCap.baseColor,
        colorB: phaseCol,
        count: 18,
        speed: 0.72,
        size: 1.3,
        spread: 0.12,
      });
    }

    // Subtle standby tether for the inactive capsule (when multi-agent is enabled)
    if (inactiveCap.group.visible) {
      const dockMidInact = inactiveCap.group.position
        .clone()
        .lerp(inactiveCap.dockTarget, 0.5)
        .add(new THREE.Vector3(0, 0.5, 0.5));
      lineSpecs.push({
        key: `agent-dock-${inactiveRole}`,
        p0: inactiveCap.group.position.clone(),
        p1: dockMidInact,
        p2: inactiveCap.dockTarget.clone(),
        colorA: inactiveCap.baseColor,
        colorB: new THREE.Color(0x334155),
        baseAlpha: 0.08,
        pulseAlpha: 0.08,
        speed: 0.25,
        density: 1.4,
      });
    }

    // 4b. Inter-Agent Message Bus Bridge (КОДЕР ⇄ РЕВЬЮЕР)
    if (s.multiAgent && this.capsules.reviewer.group.visible) {
      const pCoder = this.capsules.coder.group.position.clone().add(new THREE.Vector3(0, 1.15, 0));
      const pRev = this.capsules.reviewer.group.position.clone().add(new THREE.Vector3(0, 1.15, 0));
      const bridgePeak = new THREE.Vector3(0, Math.max(lmHeadPos.y + 0.9, 13.8), 3.6);
      const isHandoffActive = this.handoffProgress < 1.0 && Boolean(s.handoffFrom && s.handoffTo);
      const fromPos = s.handoffFrom === 'reviewer' ? pRev : pCoder;
      const toPos = s.handoffFrom === 'reviewer' ? pCoder : pRev;
      const handoffCol =
        s.phase === 'revise'
          ? new THREE.Color(0xfb7185)
          : s.phase === 'approved'
            ? new THREE.Color(0x10b981)
            : new THREE.Color(0xfbbf24);

      lineSpecs.push({
        key: 'agent-message-bus',
        p0: fromPos,
        p1: bridgePeak,
        p2: toPos,
        colorA: isHandoffActive ? handoffCol : new THREE.Color(0x38bdf8),
        colorB: isHandoffActive ? handoffCol : new THREE.Color(0xc084fc),
        baseAlpha: isHandoffActive ? 0.45 : 0.11,
        pulseAlpha: isHandoffActive ? 0.95 : 0.16,
        speed: isHandoffActive ? 1.85 : 0.3,
        density: 2.0,
      });

      if (isHandoffActive) {
        this.handoffProgress = Math.min(1.0, this.handoffProgress + dt * 0.42);
        const u = this.handoffProgress;
        const inv = 1 - u;
        const orbPos = new THREE.Vector3()
          .addScaledVector(fromPos, inv * inv)
          .addScaledVector(bridgePeak, 2 * inv * u)
          .addScaledVector(toPos, u * u);
        this.handoffOrb.position.copy(orbPos);
        this.handoffOrb.visible = true;
        this.handoffOrbMat.color.copy(handoffCol);
        this.handoffOrbMat.opacity = Math.sin(u * Math.PI) * 0.95 * this.appearFade;
        this.handoffLabel.visible = this.labelsVisible && u > 0.05 && u < 0.95;
        this.handoffLabel.element.textContent = s.handoffLabel || 'Передача контекста →';

        particleSpecs.push({
          p0: fromPos,
          p1: bridgePeak,
          p2: toPos,
          colorA: handoffCol,
          colorB: toPos === pRev ? new THREE.Color(0xc084fc) : new THREE.Color(0x38bdf8),
          count: 22,
          speed: 0.95,
          size: 1.5,
          spread: 0.14,
        });
      } else {
        this.handoffOrb.visible = false;
        this.handoffLabel.visible = false;
      }
    } else {
      this.handoffOrb.visible = false;
      this.handoffLabel.visible = false;
    }

    // 4c. Closed Cybernetic Tool Loop: `LM Head Summit -> Active Tool Node -> Base Token Runway`
    if (s.activeTool) {
      const tn = this.toolNodes[s.activeTool];
      const toolCol = !s.toolStatusOk ? new THREE.Color(0xf43f5e) : tn.baseColor;
      const summitSrc = lmHeadPos.clone().add(new THREE.Vector3(0.4, 0.2, 0.2));
      const outCtrl = new THREE.Vector3(
        (summitSrc.x + tn.anchor.x) * 0.55 + 2.2,
        Math.max(summitSrc.y, tn.anchor.y) + 0.8,
        Math.max(summitSrc.z, tn.anchor.z) + 1.8,
      );
      const isOut = s.toolDirection === 'out' || s.toolDirection === 'exec';
      const isRet = s.toolDirection === 'return' || s.toolDirection === 'exec';

      // Outgoing action arc: LM Head -> Tool Node
      lineSpecs.push({
        key: 'agent-loop-out',
        p0: summitSrc,
        p1: outCtrl,
        p2: tn.anchor.clone(),
        colorA: activeCap.baseColor,
        colorB: toolCol,
        baseAlpha: isOut ? 0.42 : 0.16,
        pulseAlpha: isOut ? 0.96 : 0.25,
        speed: isOut ? 1.65 : 0.45,
        density: 2.5,
      });

      if (isOut) {
        particleSpecs.push({
          p0: summitSrc,
          p1: outCtrl,
          p2: tn.anchor.clone(),
          colorA: activeCap.baseColor,
          colorB: toolCol,
          count: 20,
          speed: 0.82,
          size: 1.38,
          spread: 0.12,
        });
      }

      // Observation Return Arc: Tool Node -> Token Runway / Base of Tower
      const retDst = tokenAnchor.clone().add(new THREE.Vector3(1.2, 0.25, 0.4));
      const retCtrl = new THREE.Vector3(
        (tn.anchor.x + retDst.x) * 0.5 + 1.4,
        Math.min(tn.anchor.y, 1.4) - 0.65,
        Math.max(tn.anchor.z, retDst.z) + 2.2,
      );
      lineSpecs.push({
        key: 'agent-loop-return',
        p0: tn.anchor.clone(),
        p1: retCtrl,
        p2: retDst,
        colorA: toolCol,
        colorB: new THREE.Color(0x34d399),
        baseAlpha: isRet ? 0.42 : 0.12,
        pulseAlpha: isRet ? 0.95 : 0.18,
        speed: isRet ? 1.55 : 0.4,
        density: 2.4,
      });

      if (isRet) {
        particleSpecs.push({
          p0: tn.anchor.clone(),
          p1: retCtrl,
          p2: retDst,
          colorA: toolCol,
          colorB: new THREE.Color(0x34d399),
          count: 18,
          speed: 0.78,
          size: 1.32,
          spread: 0.11,
        });
      }

      // If Vision preview inspection is active, shoot a cross-stage beam straight into VisionStage3D!
      if (s.activeTool === 'vision' || (Date.now() - s.visionPulseStamp < 6000 && s.visionPulseStamp > 0)) {
        const visCtrl = new THREE.Vector3(0, 1.2, 7.2);
        lineSpecs.push({
          key: 'agent-vision-bridge',
          p0: this.toolNodes.vision.anchor.clone(),
          p1: visCtrl,
          p2: this.visionPlateAnchor.clone(),
          colorA: new THREE.Color(0xa78bfa),
          colorB: new THREE.Color(0x38bdf8),
          baseAlpha: 0.34,
          pulseAlpha: 0.9,
          speed: 1.4,
          density: 2.6,
        });
        particleSpecs.push({
          p0: this.toolNodes.vision.anchor.clone(),
          p1: visCtrl,
          p2: this.visionPlateAnchor.clone(),
          colorA: new THREE.Color(0xa78bfa),
          colorB: new THREE.Color(0x38bdf8),
          count: 16,
          speed: 0.85,
          size: 1.25,
          spread: 0.1,
        });
      }
    }

    this.latestParticleSpecs = particleSpecs;
    this.flowLines.syncLines(lineSpecs, t);
    this.flowLines.update(dt, t, this.appearFade);
  }
}

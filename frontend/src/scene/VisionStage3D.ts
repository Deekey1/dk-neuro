import * as THREE from 'three';
import { CSS2DObject as LabelObject } from 'three/examples/jsm/renderers/CSS2DRenderer.js';
import type { InspectedElement, VisionInitInfo, VisionStepTrace } from '../types';
import { PersistentFlowLines, type FlowLineSpec } from './PersistentFlowLines';
import type { BezierStreamSpec } from './ParticlePool';

interface VisionPatchMeshRec {
  idx: number;
  row: number;
  col: number;
  mesh: THREE.Mesh;
  mat: THREE.MeshBasicMaterial;
  baseColor: THREE.Color;
  baseLocalPos: THREE.Vector3;
  saliency: number;
  currentLift: number;
  currentFocus: number;
}

interface VisionTokenNodeRec {
  idx: number;
  mesh: THREE.Mesh;
  mat: THREE.MeshBasicMaterial;
  baseColor: THREE.Color;
  worldAnchor: THREE.Vector3;
  currentGlow: number;
}

export interface VisionStageCallbacks {
  onRegisterClickable: (
    obj: THREE.Object3D,
    el: InspectedElement,
    focusPos: THREE.Vector3,
    boxSize?: THREE.Vector3,
  ) => void;
  onUnregisterClickable: (obj: THREE.Object3D) => void;
}

/**
 * 3D Vision Analysis Stage (`Image Plate -> ViT Patch Grid -> mmproj Projector -> LLM Flows`).
 * Positioned cleanly on the front-left flank of the 3D transformer stack so both
 * image-patch relief and cross-modal particle flows are clearly visible without clutter.
 */
export class VisionStage3D {
  public readonly rootGroup = new THREE.Group();
  private readonly platePivot = new THREE.Group();
  private readonly projectorGroup = new THREE.Group();
  private readonly flowGroup = new THREE.Group();
  private readonly flowLines: PersistentFlowLines;
  private readonly callbacks: VisionStageCallbacks;

  private currentInfo: VisionInitInfo | null = null;
  private currentStep: VisionStepTrace | null = null;

  private imageTexture: THREE.Texture | null = null;
  private scanBarMesh: THREE.Mesh | null = null;
  private scanBarMat: THREE.MeshBasicMaterial | null = null;
  private frameWireMat: THREE.LineBasicMaterial | null = null;
  private plateMat: THREE.MeshBasicMaterial | null = null;
  private patchRecs: VisionPatchMeshRec[] = [];
  private vtokRecs: VisionTokenNodeRec[] = [];
  private clickTargets: THREE.Object3D[] = [];
  private labels: LabelObject[] = [];

  private appearProgress = 0;
  private targetVisible = false;
  private plateWidth = 3.8;
  private plateHeight = 2.8;
  private latestParticleSpecs: BezierStreamSpec[] = [];

  // Fixed world anchors harmonized with NeuroScene (stack x in [-7.7, +7.7], RAG at +9.85)
  private readonly plateCenter = new THREE.Vector3(-10.35, 2.45, 2.65);
  private readonly plateRotY = 0.34;
  private readonly projectorCenter = new THREE.Vector3(-7.35, 1.55, 2.35);

  constructor(parentScene: THREE.Scene, callbacks: VisionStageCallbacks) {
    this.callbacks = callbacks;
    this.rootGroup.name = 'VisionStage3D';
    this.rootGroup.visible = false;

    this.platePivot.position.copy(this.plateCenter);
    this.platePivot.rotation.y = this.plateRotY;
    this.rootGroup.add(this.platePivot);

    this.projectorGroup.position.copy(this.projectorCenter);
    this.projectorGroup.rotation.y = 0.2;
    this.rootGroup.add(this.projectorGroup);

    this.rootGroup.add(this.flowGroup);
    this.flowLines = new PersistentFlowLines(this.flowGroup);

    parentScene.add(this.rootGroup);
  }

  public hasImage(): boolean {
    return this.currentInfo !== null;
  }

  public getVisionInfo(): VisionInitInfo | null {
    return this.currentInfo;
  }

  public getParticleStreams(): BezierStreamSpec[] {
    return this.targetVisible && this.appearProgress > 0.08 ? this.latestParticleSpecs : [];
  }

  public clear(): void {
    this.targetVisible = false;
    this.currentInfo = null;
    this.currentStep = null;
    this.latestParticleSpecs = [];
    this.flowLines.retireAll();
    this.disposeSceneObjects();
    this.rootGroup.visible = false;
    this.appearProgress = 0;
  }

  private disposeSceneObjects(): void {
    for (const obj of this.clickTargets) {
      this.callbacks.onUnregisterClickable(obj);
    }
    this.clickTargets = [];
    for (const lbl of this.labels) {
      lbl.parent?.remove(lbl);
    }
    this.labels = [];

    const cleanGroup = (grp: THREE.Group) => {
      while (grp.children.length > 0) {
        const ch = grp.children[0];
        grp.remove(ch);
        ch.traverse((node) => {
          const m = node as THREE.Mesh;
          if (m.geometry) m.geometry.dispose();
          if (m.material) {
            if (Array.isArray(m.material)) m.material.forEach((mm) => mm.dispose());
            else m.material.dispose();
          }
        });
      }
    };
    cleanGroup(this.platePivot);
    cleanGroup(this.projectorGroup);

    if (this.imageTexture) {
      this.imageTexture.dispose();
      this.imageTexture = null;
    }
    this.patchRecs = [];
    this.vtokRecs = [];
    this.scanBarMesh = null;
    this.scanBarMat = null;
    this.frameWireMat = null;
    this.plateMat = null;
  }

  public setVisionImage(info: VisionInitInfo | null): void {
    if (!info) {
      this.clear();
      return;
    }
    if (this.currentInfo && this.currentInfo.image_id === info.image_id && this.patchRecs.length > 0) {
      this.currentInfo = info;
      this.targetVisible = true;
      this.rootGroup.visible = true;
      return;
    }

    this.disposeSceneObjects();
    this.currentInfo = info;
    this.currentStep = null;
    this.targetVisible = true;
    this.rootGroup.visible = true;
    this.appearProgress = 0.01;

    const aspect = Math.max(0.55, Math.min(1.85, info.aspect || 1.33));
    if (aspect >= 1.0) {
      this.plateWidth = 3.9;
      this.plateHeight = 3.9 / aspect;
    } else {
      this.plateHeight = 3.6;
      this.plateWidth = 3.6 * aspect;
    }

    // 1) Backing frosted dark glass slab
    const backSlab = new THREE.Mesh(
      new THREE.BoxGeometry(this.plateWidth + 0.24, this.plateHeight + 0.24, 0.1),
      new THREE.MeshStandardMaterial({
        color: 0x0b1220,
        roughness: 0.45,
        metalness: 0.25,
        transparent: true,
        opacity: 0.84,
      }),
    );
    backSlab.position.set(0, 0, -0.07);
    this.platePivot.add(backSlab);

    // Subtle luminous cyan/amber perimeter border
    const borderColor = info.supports_vision ? 0x38bdf8 : 0xf59e0b;
    this.frameWireMat = new THREE.LineBasicMaterial({
      color: borderColor,
      transparent: true,
      opacity: 0.72,
    });
    const frameWire = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(this.plateWidth + 0.26, this.plateHeight + 0.26, 0.12)),
      this.frameWireMat,
    );
    frameWire.position.set(0, 0, -0.06);
    this.platePivot.add(frameWire);

    // 2) Real uploaded image surface (loaded asynchronously into CanvasTexture)
    this.plateMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.92,
      side: THREE.DoubleSide,
    });
    const imgPlane = new THREE.Mesh(new THREE.PlaneGeometry(this.plateWidth, this.plateHeight), this.plateMat);
    imgPlane.position.set(0, 0, 0.005);
    this.platePivot.add(imgPlane);

    if (info.preview_data_url) {
      const imgEl = new Image();
      imgEl.onload = () => {
        if (!this.plateMat) return;
        const tex = new THREE.Texture(imgEl);
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.needsUpdate = true;
        if (this.imageTexture) this.imageTexture.dispose();
        this.imageTexture = tex;
        this.plateMat.map = tex;
        this.plateMat.needsUpdate = true;
      };
      imgEl.src = info.preview_data_url;
    }

    // 3) ViT 3D Patch Grid overlay (individual floating tiles colored by real RGB & lifted by saliency)
    const cols = Math.max(1, info.grid_cols);
    const rows = Math.max(1, info.grid_rows);
    const cellW = this.plateWidth / cols;
    const cellH = this.plateHeight / rows;
    const tileGeo = new THREE.BoxGeometry(cellW * 0.88, cellH * 0.88, 0.038);

    for (const p of info.patches) {
      const lx = -this.plateWidth * 0.5 + (p.col + 0.5) * cellW;
      const ly = this.plateHeight * 0.5 - (p.row + 0.5) * cellH;
      const baseColor = new THREE.Color(p.hex || '#38bdf8');
      const mat = new THREE.MeshBasicMaterial({
        color: baseColor.clone(),
        transparent: true,
        opacity: 0.22 + p.saliency * 0.34,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(tileGeo, mat);
      const baseLocal = new THREE.Vector3(lx, ly, 0.04);
      mesh.position.copy(baseLocal);
      this.platePivot.add(mesh);
      this.patchRecs.push({
        idx: p.idx,
        row: p.row,
        col: p.col,
        mesh,
        mat,
        baseColor,
        baseLocalPos: baseLocal,
        saliency: p.saliency,
        currentLift: 0,
        currentFocus: p.saliency,
      });
    }

    // Subtle horizontal ViT scan laser bar
    this.scanBarMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.scanBarMesh = new THREE.Mesh(new THREE.PlaneGeometry(this.plateWidth + 0.14, 0.07), this.scanBarMat);
    this.scanBarMesh.position.set(0, 0, 0.22);
    this.platePivot.add(this.scanBarMesh);

    // Plate header label
    const pDiv = document.createElement('div');
    pDiv.className = 'scene-label-chip vision-chip';
    pDiv.innerHTML = `<span class="v-dot"></span>VISION · ${info.width}×${info.height} · ${info.vision_tokens_count} tok`;
    const pLbl = new LabelObject(pDiv);
    pLbl.position.set(0, this.plateHeight * 0.5 + 0.42, 0.06);
    this.platePivot.add(pLbl);
    this.labels.push(pLbl);

    // Clickable hitbox for Image Plate
    const plateHit = new THREE.Mesh(
      new THREE.BoxGeometry(this.plateWidth + 0.3, this.plateHeight + 0.3, 0.5),
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    this.platePivot.add(plateHit);
    this.clickTargets.push(plateHit);
    this.callbacks.onRegisterClickable(
      plateHit,
      {
        kind: 'vision',
        label: `Vision Encoder (${info.grid_cols}×${info.grid_rows} ViT-патчи · ${info.vision_tokens_count} токенов)`,
      },
      this.plateCenter.clone(),
      new THREE.Vector3(this.plateWidth + 0.4, this.plateHeight + 0.4, 0.4),
    );

    // 4) Multimodal Projector (`ViT + mmproj`) compact crystal rack
    const projBox = new THREE.Mesh(
      new THREE.BoxGeometry(0.95, 2.35, 0.65),
      new THREE.MeshStandardMaterial({
        color: 0x0f172a,
        roughness: 0.3,
        metalness: 0.4,
        transparent: true,
        opacity: 0.72,
      }),
    );
    this.projectorGroup.add(projBox);
    const projWire = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(0.98, 2.38, 0.68)),
      new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.55 }),
    );
    this.projectorGroup.add(projWire);

    const vtoks = info.visual_tokens || [];
    const nVt = Math.max(1, vtoks.length);
    const vtGeo = new THREE.BoxGeometry(0.62, 0.22, 0.38);
    this.projectorGroup.updateMatrixWorld(true);
    for (let i = 0; i < vtoks.length; i++) {
      const vt = vtoks[i];
      const vy = 0.85 - (i / Math.max(1, nVt - 1)) * 1.7;
      const col = new THREE.Color(vt.hex || '#38bdf8');
      const mat = new THREE.MeshBasicMaterial({
        color: col.clone(),
        transparent: true,
        opacity: 0.75,
      });
      const mesh = new THREE.Mesh(vtGeo, mat);
      mesh.position.set(0, vy, 0.08);
      this.projectorGroup.add(mesh);

      const worldAnchor = new THREE.Vector3(0, vy, 0.08);
      this.projectorGroup.localToWorld(worldAnchor);
      this.vtokRecs.push({
        idx: vt.idx,
        mesh,
        mat,
        baseColor: col,
        worldAnchor,
        currentGlow: 0.5,
      });
    }

    const prDiv = document.createElement('div');
    prDiv.className = 'scene-label-chip vision-proj-chip';
    prDiv.textContent = info.supports_vision ? 'ViT · mmproj' : 'ViT (preview)';
    const prLbl = new LabelObject(prDiv);
    prLbl.position.set(0, 1.48, 0);
    this.projectorGroup.add(prLbl);
    this.labels.push(prLbl);

    const projHit = new THREE.Mesh(
      new THREE.BoxGeometry(1.1, 2.5, 0.8),
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    this.projectorGroup.add(projHit);
    this.clickTargets.push(projHit);
    this.callbacks.onRegisterClickable(
      projHit,
      {
        kind: 'vision',
        label: `Multimodal Projector (${info.mmproj_name || 'mmproj'} · 2×2 Spatial Merge)`,
      },
      this.projectorCenter.clone(),
      new THREE.Vector3(1.1, 2.5, 0.8),
    );
  }

  public updateStepFocus(step: VisionStepTrace | null): void {
    this.currentStep = step;
  }

  public update(
    dt: number,
    elapsed: number,
    phase: 'idle' | 'tokenizing' | 'prefill' | 'active',
    layerY: number[],
    tokenEntryPos: THREE.Vector3,
    collapseFade: number,
  ): void {
    if (!this.currentInfo || !this.targetVisible) {
      this.rootGroup.visible = false;
      this.latestParticleSpecs = [];
      return;
    }

    const effFade = Math.max(0, Math.min(1, collapseFade));
    if (effFade <= 0.01) {
      this.rootGroup.visible = false;
      this.latestParticleSpecs = [];
      return;
    }
    this.rootGroup.visible = true;

    // Smooth entry emergence
    this.appearProgress += (1.0 - this.appearProgress) * Math.min(1, dt * 4.2);
    const scaleVal = 0.82 + 0.18 * this.appearProgress;
    this.platePivot.scale.setScalar(scaleVal);
    this.projectorGroup.scale.setScalar(scaleVal);
    if (this.plateMat) {
      this.plateMat.opacity = 0.92 * this.appearProgress * effFade;
    }
    if (this.frameWireMat) {
      this.frameWireMat.opacity = (0.55 + 0.2 * Math.sin(elapsed * 2.1)) * this.appearProgress * effFade;
    }

    // Scanning bar sweeps smoothly during prefill / tokenizing
    if (this.scanBarMesh && this.scanBarMat) {
      const scanning = phase === 'prefill' || phase === 'tokenizing';
      const targetOp = scanning ? 0.58 * effFade : 0.12 * effFade;
      this.scanBarMat.opacity += (targetOp - this.scanBarMat.opacity) * Math.min(1, dt * 5.0);
      const scanT = (elapsed * (scanning ? 0.85 : 0.22)) % 1.0;
      const scanY = this.plateHeight * 0.5 - scanT * this.plateHeight;
      this.scanBarMesh.position.y = scanY;
    }

    // Smooth ViT patch relief & focus heatmap
    const pWeights = this.currentStep?.patch_weights || [];
    const hotColor = new THREE.Color(0x38bdf8);
    const peakColor = new THREE.Color(0xfbbf24);

    this.platePivot.updateMatrixWorld(true);
    const patchWorldCenters: Array<{ idx: number; pos: THREE.Vector3; weight: number; color: THREE.Color }> = [];

    for (const rec of this.patchRecs) {
      const focusW = pWeights.length > rec.idx ? pWeights[rec.idx] : rec.saliency;
      const targetFocus = phase === 'active' ? focusW : rec.saliency;
      rec.currentFocus += (targetFocus - rec.currentFocus) * Math.min(1, dt * 5.5);

      const waveBoost = phase === 'prefill' ? 0.12 * Math.sin(elapsed * 4.0 - rec.row * 0.55) : 0;
      const targetLift = 0.03 + rec.currentFocus * (phase === 'active' ? 0.34 : 0.24) + Math.max(0, waveBoost);
      rec.currentLift += (targetLift - rec.currentLift) * Math.min(1, dt * 6.0);
      rec.mesh.position.z = rec.baseLocalPos.z + rec.currentLift;

      // Blend patch RGB with cyan/amber focus glow
      const glowC = rec.baseColor.clone();
      if (rec.currentFocus > 0.65) {
        glowC.lerp(peakColor, (rec.currentFocus - 0.65) * 1.6);
      } else if (rec.currentFocus > 0.35) {
        glowC.lerp(hotColor, (rec.currentFocus - 0.35) * 0.9);
      }
      rec.mat.color.copy(glowC);
      rec.mat.opacity = (0.12 + rec.currentFocus * 0.56) * this.appearProgress * effFade;

      const wp = rec.mesh.position.clone();
      this.platePivot.localToWorld(wp);
      patchWorldCenters.push({ idx: rec.idx, pos: wp, weight: rec.currentFocus, color: glowC });
    }

    // Update Projector Vision-Token Crystals
    const vtWeights = this.currentStep?.visual_token_weights || [];
    this.projectorGroup.updateMatrixWorld(true);
    for (let i = 0; i < this.vtokRecs.length; i++) {
      const vt = this.vtokRecs[i];
      const w = vtWeights.length > i ? vtWeights[i] : 0.45;
      vt.currentGlow += (w - vt.currentGlow) * Math.min(1, dt * 5.0);
      const sc = 0.88 + vt.currentGlow * 0.48;
      vt.mesh.scale.set(sc, 1.0, sc);
      vt.mat.color.copy(vt.baseColor).lerp(peakColor, Math.min(0.65, vt.currentGlow * 0.7));
      vt.mat.opacity = (0.42 + vt.currentGlow * 0.52) * this.appearProgress * effFade;
      vt.worldAnchor.copy(vt.mesh.position);
      this.projectorGroup.localToWorld(vt.worldAnchor);
    }

    // Build smooth morphing Flow Lines & Particle Streams:
    //   1) Top salient/focused patches -> ViT mmproj crystals
    //   2) ViT mmproj crystals -> Token Runway & lower/mid transformer layers
    const lineSpecs: FlowLineSpec[] = [];
    const particleSpecs: BezierStreamSpec[] = [];

    const sortedPatches = [...patchWorldCenters].sort((a, b) => b.weight - a.weight).slice(0, 6);
    const cyanTone = new THREE.Color(0x22d3ee);
    for (let i = 0; i < sortedPatches.length; i++) {
      const sp = sortedPatches[i];
      const dstNode = this.vtokRecs[i % Math.max(1, this.vtokRecs.length)];
      if (!dstNode) continue;
      const p0 = sp.pos;
      const p2 = dstNode.worldAnchor;
      const p1 = p0.clone().lerp(p2, 0.5).add(new THREE.Vector3(0, 0.25 + (i % 3) * 0.14, 0.55));
      lineSpecs.push({
        key: `vis_p2m_${i}`,
        p0,
        p1,
        p2,
        colorA: sp.color,
        colorB: cyanTone,
        speed: phase === 'prefill' ? 0.9 : 0.55,
        density: 2.2,
        baseAlpha: 0.16 + sp.weight * 0.26,
        pulseAlpha: 0.32 + sp.weight * 0.35,
      });
      particleSpecs.push({
        key: `vis_p2m_${i}`,
        p0,
        p1,
        p2,
        colorA: sp.color,
        colorB: cyanTone,
        count: phase === 'prefill' ? 6 : 4,
        speed: phase === 'prefill' ? 0.52 : 0.34,
        size: 1.05,
        spread: 0.05,
        group: 'vision_p2m',
      });
    }

    // Projector -> Token Runway & L1/L3 cross-modal shelves (only once prefill or active)
    if (phase === 'prefill' || phase === 'active') {
      const l0Y = layerY[0] ?? 2.95;
      const lMidY = layerY[Math.min(2, Math.max(0, layerY.length - 1))] ?? 6.2;
      for (let i = 0; i < Math.min(4, this.vtokRecs.length); i++) {
        const vt = this.vtokRecs[i];
        const p0 = vt.worldAnchor;
        // Alternate feeding Token Runway and Attention shelves on L1/L3
        const p2 =
          i < 2
            ? tokenEntryPos.clone().add(new THREE.Vector3(-1.8 + i * 1.1, 0.12, 0.1))
            : new THREE.Vector3(-4.2, i === 2 ? l0Y : lMidY, 0.15);
        const p1 = p0.clone().lerp(p2, 0.5).add(new THREE.Vector3(0.4, 0.75, 0.65));
        const colA = vt.baseColor.clone().lerp(hotColor, 0.35);
        const colB = i < 2 ? cyanTone : peakColor;
        lineSpecs.push({
          key: `vis_m2l_${i}`,
          p0,
          p1,
          p2,
          colorA: colA,
          colorB: colB,
          speed: 0.68,
          density: 2.4,
          baseAlpha: 0.16 + vt.currentGlow * 0.28,
          pulseAlpha: 0.35 + vt.currentGlow * 0.36,
        });
        particleSpecs.push({
          key: `vis_m2l_${i}`,
          p0,
          p1,
          p2,
          colorA: colA,
          colorB: colB,
          count: 5,
          speed: 0.36,
          size: 1.15,
          spread: 0.06,
          group: 'vision_m2l',
        });
      }
    }

    this.flowLines.syncLines(lineSpecs, elapsed);
    this.flowLines.update(dt, elapsed, effFade);
    this.latestParticleSpecs = particleSpecs;
  }
}

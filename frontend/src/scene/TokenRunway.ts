import * as THREE from 'three';
import { CSS2DObject as LabelObject } from 'three/examples/jsm/renderers/CSS2DRenderer.js';
import type { InspectedElement } from '../types';

export interface TokenVisualTarget {
  key: string;
  pos: number;
  id: number;
  display: string;
  subText: string;
  subClass: string;
  x: number;
  width: number;
  pillarH: number;
  color: THREE.Color;
  pillarOpacity: number;
  frameOpacity: number;
  showPin: boolean;
  showFeeder: boolean;
  clickableMeta?: {
    element: InspectedElement;
    label: string;
  };
  barcodeTexture?: THREE.CanvasTexture | null;
}

interface ManagedTokenNode {
  key: string;
  pos: number;
  group: THREE.Group;
  pillar: THREE.Mesh;
  pillarMat: THREE.MeshBasicMaterial;
  frame: THREE.LineSegments;
  frameMat: THREE.LineBasicMaterial;
  pin: THREE.Mesh;
  pinMat: THREE.MeshBasicMaterial;
  hit: THREE.Mesh;
  barcodePlane: THREE.Mesh;
  barcodeMat: THREE.MeshBasicMaterial;
  label: LabelObject;
  feederLine: THREE.Line;
  feederMat: THREE.LineBasicMaterial;

  // Current animated state
  curX: number;
  curY: number;
  curZ: number;
  curWidth: number;
  curPillarH: number;
  curScale: number;
  curAlpha: number;
  curPillarOp: number;
  curFrameOp: number;
  curColor: THREE.Color;
  curFeederDraw: number;

  // Target state
  targetX: number;
  targetY: number;
  targetZ: number;
  targetWidth: number;
  targetPillarH: number;
  targetScale: number;
  targetAlpha: number;
  targetPillarOp: number;
  targetFrameOp: number;
  targetColor: THREE.Color;
  showPin: boolean;
  showFeeder: boolean;
  retiring: boolean;

  lastHtml: string;
  onClick?: () => void;
}

const TOKEN_BASE_Y = 0.22;
const TOKEN_BASE_Z = 2.05;
const PROMPT_ORIGIN_X = -0.4;
const PROMPT_ORIGIN_Y = -0.92;
const PROMPT_ORIGIN_Z = 2.72;

const UNIT_BOX_GEO = new THREE.BoxGeometry(1, 1, 0.48);
const UNIT_FRAME_GEO = new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 0.1, 0.56));
const PIN_GEO = new THREE.SphereGeometry(0.045, 10, 10);
const UNIT_BARCODE_GEO = new THREE.PlaneGeometry(1, 0.18);

function escHtml(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function buildFeederPoints(tx: number, ty: number, tz: number): THREE.Vector3[] {
  const src = new THREE.Vector3(
    PROMPT_ORIGIN_X + (tx - PROMPT_ORIGIN_X) * 0.35,
    PROMPT_ORIGIN_Y,
    PROMPT_ORIGIN_Z,
  );
  const dst = new THREE.Vector3(tx, ty, tz);
  const ctrl = new THREE.Vector3((src.x + dst.x) * 0.5, -0.34, (src.z + dst.z) * 0.5);
  return new THREE.QuadraticBezierCurve3(src, ctrl, dst).getPoints(14);
}

/**
 * Persistent smooth token runway.
 * Tokens organically emerge from the 3D PROMPT > platform, smoothly glide sideways
 * as text is typed or generated, breathe vertically with attention weights, and
 * smoothly shrink & fade out when removed.
 */
export class PersistentTokenRunway {
  public readonly group: THREE.Group;
  private readonly linesGroup: THREE.Group;
  private readonly nodes = new Map<string, ManagedTokenNode>();
  private readonly onRegisterClickable: (
    obj: THREE.Object3D,
    el: InspectedElement,
    focusPos: THREE.Vector3,
  ) => void;
  private readonly onUnregisterClickable: (obj: THREE.Object3D) => void;
  private readonly onSelect: (el: InspectedElement, focusPos: THREE.Vector3) => void;

  constructor(
    tokenGroup: THREE.Group,
    feederLinesGroup: THREE.Group,
    cbs: {
      onRegisterClickable: (obj: THREE.Object3D, el: InspectedElement, focusPos: THREE.Vector3) => void;
      onUnregisterClickable: (obj: THREE.Object3D) => void;
      onSelect: (el: InspectedElement, focusPos: THREE.Vector3) => void;
    },
  ) {
    this.group = tokenGroup;
    this.linesGroup = feederLinesGroup;
    this.onRegisterClickable = cbs.onRegisterClickable;
    this.onUnregisterClickable = cbs.onUnregisterClickable;
    this.onSelect = cbs.onSelect;
  }

  public get activeCount(): number {
    let n = 0;
    this.nodes.forEach((node) => {
      if (!node.retiring) n++;
    });
    return n;
  }

  public getTipPosition(pos: number): THREE.Vector3 | null {
    for (const node of this.nodes.values()) {
      if (!node.retiring && node.pos === pos) {
        return new THREE.Vector3(node.targetX, TOKEN_BASE_Y + node.targetPillarH, TOKEN_BASE_Z);
      }
    }
    return null;
  }

  public retireAll(): void {
    this.nodes.forEach((node) => {
      node.retiring = true;
      node.targetAlpha = 0;
      node.targetScale = 0.22;
      node.targetY = PROMPT_ORIGIN_Y + 0.15;
    });
  }

  public clearImmediate(): void {
    this.nodes.forEach((node) => this.disposeNode(node));
    this.nodes.clear();
  }

  public syncTokens(targets: TokenVisualTarget[]): Map<number, THREE.Vector3> {
    const seen = new Set<string>();
    const tips = new Map<number, THREE.Vector3>();

    for (const tgt of targets) {
      seen.add(tgt.key);
      let node = this.nodes.get(tgt.key);
      const isNew = !node;

      if (!node) {
        node = this.createNode(tgt);
        this.nodes.set(tgt.key, node);
      }

      node.retiring = false;
      node.pos = tgt.pos;
      node.targetX = tgt.x;
      node.targetY = TOKEN_BASE_Y;
      node.targetZ = TOKEN_BASE_Z;
      node.targetWidth = tgt.width;
      node.targetPillarH = tgt.pillarH;
      node.targetScale = 1.0;
      node.targetAlpha = 1.0;
      node.targetPillarOp = tgt.pillarOpacity;
      node.targetFrameOp = tgt.frameOpacity;
      node.targetColor.copy(tgt.color);
      node.showPin = tgt.showPin;
      node.showFeeder = tgt.showFeeder;

      if (isNew) {
        node.curColor.copy(tgt.color);
        node.curWidth = tgt.width;
      }

      // Update barcode texture if supplied
      if (tgt.barcodeTexture) {
        if (node.barcodeMat.map && node.barcodeMat.map !== tgt.barcodeTexture) {
          node.barcodeMat.map.dispose();
        }
        node.barcodeMat.map = tgt.barcodeTexture;
        node.barcodeMat.needsUpdate = true;
        node.barcodePlane.visible = true;
      } else {
        node.barcodePlane.visible = false;
      }

      // Update label HTML ONLY if content actually changed (prevents DOM flicker)
      const html = `<div class="txt-tok-wrap"><span class="${tgt.subClass}">${escHtml(tgt.display)}</span>${
        tgt.subText ? `<span class="txt-tok-weight">${escHtml(tgt.subText)}</span>` : ''
      }</div>`;
      if (node.lastHtml !== html) {
        node.label.element.innerHTML = html;
        node.lastHtml = html;
      }

      const tip = new THREE.Vector3(tgt.x, TOKEN_BASE_Y + tgt.pillarH, TOKEN_BASE_Z);
      tips.set(tgt.pos, tip);

      if (tgt.clickableMeta) {
        const metaEl = tgt.clickableMeta.element;
        node.onClick = () => this.onSelect(metaEl, tip);
        this.onRegisterClickable(node.hit, metaEl, tip);
      }
    }

    // Smoothly retire tokens no longer present
    this.nodes.forEach((node, key) => {
      if (!seen.has(key) && !node.retiring) {
        node.retiring = true;
        node.targetAlpha = 0;
        node.targetScale = 0.2;
        node.targetY = PROMPT_ORIGIN_Y + 0.1;
        this.onUnregisterClickable(node.hit);
      }
    });

    return tips;
  }

  private createNode(tgt: TokenVisualTarget): ManagedTokenNode {
    const group = new THREE.Group();
    // Spawn directly from the PROMPT > platform so tokens visibly grow out of the prompt!
    const spawnX = PROMPT_ORIGIN_X + (tgt.x - PROMPT_ORIGIN_X) * 0.45;
    group.position.set(spawnX, PROMPT_ORIGIN_Y + 0.15, PROMPT_ORIGIN_Z - 0.15);
    group.scale.setScalar(0.18);

    const pillarMat = new THREE.MeshBasicMaterial({
      color: tgt.color.clone(),
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const pillar = new THREE.Mesh(UNIT_BOX_GEO, pillarMat);
    group.add(pillar);

    const frameMat = new THREE.LineBasicMaterial({
      color: tgt.color.clone(),
      transparent: true,
      opacity: 0,
    });
    const frame = new THREE.LineSegments(UNIT_FRAME_GEO, frameMat);
    group.add(frame);

    const pinMat = new THREE.MeshBasicMaterial({
      color: tgt.color.clone(),
      transparent: true,
      opacity: 0,
    });
    const pin = new THREE.Mesh(PIN_GEO, pinMat);
    group.add(pin);

    const barcodeMat = new THREE.MeshBasicMaterial({
      transparent: true,
      opacity: 0,
      depthWrite: false,
    });
    const barcodePlane = new THREE.Mesh(UNIT_BARCODE_GEO, barcodeMat);
    barcodePlane.rotation.x = -Math.PI / 2;
    barcodePlane.position.set(0, 0.055, 0);
    barcodePlane.visible = false;
    group.add(barcodePlane);

    const hit = new THREE.Mesh(UNIT_BOX_GEO, new THREE.MeshBasicMaterial({ visible: false }));
    group.add(hit);

    const div = document.createElement('div');
    div.style.opacity = '0';
    div.style.cursor = 'pointer';
    const label = new LabelObject(div);
    label.position.set(0, -0.3, 0.36);
    group.add(label);

    const feederPts = buildFeederPoints(tgt.x, TOKEN_BASE_Y, TOKEN_BASE_Z);
    const feederGeo = new THREE.BufferGeometry().setFromPoints(feederPts);
    const feederMat = new THREE.LineBasicMaterial({
      color: 0x2563eb,
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const feederLine = new THREE.Line(feederGeo, feederMat);
    feederLine.geometry.setDrawRange(0, 2);
    this.linesGroup.add(feederLine);

    this.group.add(group);

    const node: ManagedTokenNode = {
      key: tgt.key,
      pos: tgt.pos,
      group,
      pillar,
      pillarMat,
      frame,
      frameMat,
      pin,
      pinMat,
      hit,
      barcodePlane,
      barcodeMat,
      label,
      feederLine,
      feederMat,

      curX: spawnX,
      curY: PROMPT_ORIGIN_Y + 0.15,
      curZ: PROMPT_ORIGIN_Z - 0.15,
      curWidth: tgt.width,
      curPillarH: 0.04,
      curScale: 0.18,
      curAlpha: 0,
      curPillarOp: tgt.pillarOpacity,
      curFrameOp: tgt.frameOpacity,
      curColor: tgt.color.clone(),
      curFeederDraw: 0,

      targetX: tgt.x,
      targetY: TOKEN_BASE_Y,
      targetZ: TOKEN_BASE_Z,
      targetWidth: tgt.width,
      targetPillarH: tgt.pillarH,
      targetScale: 1.0,
      targetAlpha: 1.0,
      targetPillarOp: tgt.pillarOpacity,
      targetFrameOp: tgt.frameOpacity,
      targetColor: tgt.color.clone(),
      showPin: tgt.showPin,
      showFeeder: tgt.showFeeder,
      retiring: false,
      lastHtml: '',
    };

    div.addEventListener('click', (e) => {
      e.stopPropagation();
      node.onClick?.();
    });

    return node;
  }

  public update(rawDt: number, collapseT: number, labelsVisible: boolean): void {
    const dt = Math.min(0.05, Math.max(0.0001, rawDt));
    const kPos = 1 - Math.exp(-10.5 * dt);
    const kH = 1 - Math.exp(-8.5 * dt);
    const kAlpha = 1 - Math.exp(-9.5 * dt);
    const toRemove: string[] = [];

    // When collapsed, gently tuck tokens softly out of the way so PROMPT <-> ANSWER is ultra-clean
    const collapseFade = 1 - Math.max(0, Math.min(1, (collapseT - 0.05) / 0.5));

    this.nodes.forEach((node, key) => {
      node.curX += (node.targetX - node.curX) * kPos;
      node.curY += (node.targetY - node.curY) * kPos;
      node.curZ += (node.targetZ - node.curZ) * kPos;
      node.curWidth += (node.targetWidth - node.curWidth) * kPos;
      node.curPillarH += (node.targetPillarH - node.curPillarH) * kH;
      node.curScale += (node.targetScale - node.curScale) * kPos;
      node.curAlpha += (node.targetAlpha - node.curAlpha) * kAlpha;
      node.curPillarOp += (node.targetPillarOp - node.curPillarOp) * kH;
      node.curFrameOp += (node.targetFrameOp - node.curFrameOp) * kH;
      node.curColor.lerp(node.targetColor, kH);

      const effAlpha = node.curAlpha * collapseFade;
      const effScale = node.curScale * (1 - collapseT * 0.45);
      const effY = node.curY - collapseT * 0.55;

      node.group.position.set(node.curX, effY, node.curZ);
      node.group.scale.setScalar(Math.max(0.01, effScale));

      const pw = Math.max(0.12, node.curWidth * 0.68);
      const ph = Math.max(0.04, node.curPillarH);
      node.pillar.scale.set(pw, ph, 1);
      node.pillar.position.set(0, ph * 0.5, 0);
      node.pillarMat.color.copy(node.curColor);
      node.pillarMat.opacity = node.curPillarOp * effAlpha;

      node.frame.scale.set(Math.max(0.14, node.curWidth * 0.78), 1, 1);
      node.frameMat.color.copy(node.curColor);
      node.frameMat.opacity = node.curFrameOp * effAlpha;

      node.pin.visible = node.showPin && effAlpha > 0.08;
      node.pin.position.set(0, ph, 0);
      node.pinMat.color.copy(node.curColor);
      node.pinMat.opacity = effAlpha;

      node.barcodePlane.scale.set(Math.max(0.14, node.curWidth * 0.74), 1, 1);
      node.barcodeMat.opacity = effAlpha;

      node.hit.scale.set(Math.max(0.2, node.curWidth * 0.84), Math.max(0.4, ph + 0.2), 1.4);
      node.hit.position.set(0, ph * 0.5, 0);

      node.label.element.style.opacity = labelsVisible ? effAlpha.toFixed(3) : '0';
      node.label.element.style.pointerEvents = effAlpha > 0.25 && labelsVisible ? 'auto' : 'none';

      // Smoothly grow feeder curve from PROMPT > to current token X
      if (node.showFeeder && !node.retiring) {
        node.curFeederDraw = Math.min(1, node.curFeederDraw + dt * 3.4);
      } else {
        node.curFeederDraw = Math.max(0, node.curFeederDraw - dt * 4.0);
      }
      const feederVis = node.showFeeder && effAlpha > 0.02 && node.curFeederDraw > 0.02;
      node.feederLine.visible = feederVis;
      if (feederVis) {
        const pts = buildFeederPoints(node.curX, effY, node.curZ);
        const posAttr = node.feederLine.geometry.getAttribute('position') as THREE.BufferAttribute;
        for (let i = 0; i < pts.length; i++) {
          posAttr.setXYZ(i, pts[i].x, pts[i].y, pts[i].z);
        }
        posAttr.needsUpdate = true;
        node.feederLine.geometry.setDrawRange(0, Math.max(2, Math.round(pts.length * node.curFeederDraw)));
        node.feederMat.opacity = 0.28 * effAlpha;
      }

      if (node.retiring && node.curAlpha < 0.02) {
        toRemove.push(key);
      }
    });

    for (const key of toRemove) {
      const node = this.nodes.get(key);
      if (node) {
        this.disposeNode(node);
        this.nodes.delete(key);
      }
    }
  }

  private disposeNode(node: ManagedTokenNode): void {
    this.onUnregisterClickable(node.hit);
    if (node.label.element.parentNode) {
      node.label.element.parentNode.removeChild(node.label.element);
    }
    if (node.barcodeMat.map) node.barcodeMat.map.dispose();
    node.pillarMat.dispose();
    node.frameMat.dispose();
    node.pinMat.dispose();
    node.barcodeMat.dispose();
    (node.hit.material as THREE.Material).dispose();
    node.feederLine.geometry.dispose();
    node.feederMat.dispose();
    this.group.remove(node.group);
    this.linesGroup.remove(node.feederLine);
  }
}

import * as THREE from 'three';
import type { Physics } from '../physics/physics';
import type { BehaviourController, BehaviourState } from './controller';
import type { Face } from './face';
import type { Voice } from './voice';

/**
 * Seeing you: within `near` metres, its eyes on screen, and nothing in between. Looking at
 * it: its eyes within `lookedAt` degrees of the middle of the screen. It keeps looking at
 * where it last saw you for `memory` seconds.
 */
export const ATTENTION = { near: 4, lookedAt: 12, memory: 1.2, smileAfter: 1.5 };

/** Flying faster than this (m/s) it shouts; landing from faster than `dizzy` it is dizzy. */
const FLIGHT = { wee: 2.5, dizzy: 3.5 };

/**
 * What the character feels and says, from what happens to it (its controller's states,
 * pokes, being held) and whether you are looking at it: moods on its face, lines in its voice,
 * and where it looks (`controller.lookAt`: the camera, while it can see it).
 */
export class Personality {
  /** Its eyes, in the world (updated each frame). */
  readonly eyes = new THREE.Vector3();
  private unseen = Infinity;
  private watched = 0;
  private laughed = false;
  /** The fastest it went this flight, and whether it shouted. */
  private airSpeed = 0;
  private shouted = false;
  private tugged = false;
  private headQ = new THREE.Quaternion();
  private losClock = Infinity;
  private lastSees = false;
  private lookTarget = new THREE.Vector3();

  constructor(
    private controller: BehaviourController,
    private face: Face,
    private voice: Voice,
    private physics: Physics,
    /** The head's ragdoll part, and where the eyes are in its frame. */
    private head: number,
    private eyeOffset: THREE.Vector3,
  ) {}

  /** Call from the controller's `onState`. */
  onState(state: BehaviourState, from: BehaviourState) {
    const f = this.face, v = this.voice, at = this.eyes;
    const speed = this.controller.last?.comVel.length() ?? 0;
    if (state !== 'standing') f.set('smile', 0);
    switch (state) {
      case 'held':
        f.set('alarm', 1);
        f.set('effort', 0);
        v.say('whoa', at);
        break;
      case 'airborne':
        f.set('alarm', 1);
        this.airSpeed = speed;
        this.shouted = false;
        break;
      case 'stumble':
        if (from === 'airborne') this.landed(this.airSpeed);
        else if (from === 'standing') {
          f.set('alarm', 0.6, 0.8);
          v.say('whoa', at, 0.6);
        }
        break;
      case 'fallen':
        f.set('alarm', 0);
        f.set('effort', 0);
        if (from === 'airborne') this.landed(Math.max(this.airSpeed, speed));
        else if (from === 'stumble' || from === 'standing') {
          f.set('wince', 0.8, 1);
          v.say('oof', at);
        }
        break;
      case 'getup':
        f.set('effort', 0.9);
        f.set('wince', 0);
        v.say('ugh', at, 0.8);
        break;
      case 'standing':
        f.set('alarm', 0);
        f.set('effort', 0);
        if (from === 'getup') v.say('hmm', at, 0.7);
        break;
    }
  }

  /** Call from the controller's `onPoke`. */
  onPoke() {
    if (this.controller.state === 'standing' || this.controller.state === 'stumble') {
      this.face.set('annoyed', 0.9, 1.2);
      this.voice.say('hey', this.eyes);
    } else this.voice.say('oof', this.eyes, 0.6);
  }

  /** Landing from a throw: a wince, and dizzy after a big one. */
  private landed(speed: number) {
    this.face.set('alarm', 0);
    this.face.set('wince', Math.min(1, 0.4 + speed / 6), 1);
    this.voice.say('oof', this.eyes, Math.min(1.3, 0.6 + speed / 6));
    if (speed > FLIGHT.dizzy) this.face.set('dizzy', 1, 4);
    this.airSpeed = 0;
  }

  /** Per frame, after physics: whether it sees you, and the face. True while the face changes. */
  update(dt: number, camera: THREE.Camera): boolean {
    const ctl = this.controller, physics = this.physics;
    if (!physics.characterPose(this.head, this.eyes, this.headQ)) return false;
    this.eyes.add(this.eyeOffset.clone().applyQuaternion(this.headQ));

    // flying: how fast (it picks up speed after it's let go), and a shout
    if (ctl.state === 'airborne') {
      const v = ctl.last?.comVel.length() ?? 0;
      this.airSpeed = Math.max(this.airSpeed, v);
      if (!this.shouted && v > FLIGHT.wee) this.shouted = this.voice.say('wee', this.eyes, Math.min(1.2, v / 4));
    }

    // seeing you (line-of-sight physics raycast throttled to ~8 Hz)
    camera.getWorldPosition(_cam);
    _to.copy(this.eyes).sub(_cam);
    const dist = _to.length();
    _ndc.copy(this.eyes).project(camera);
    const inView = dist < ATTENTION.near && _ndc.z < 1 && Math.abs(_ndc.x) < 1 && Math.abs(_ndc.y) < 1;
    this.losClock += dt;
    let sees = inView ? this.lastSees : false;
    if (!inView) {
      this.lastSees = false;
      this.losClock = Infinity;
    } else if (this.losClock >= 0.125) {
      this.losClock = 0;
      _dir.copy(_to).divideScalar(dist || 1);
      const hit = physics.raycast(_cam, _dir, dist);
      sees = !hit || hit.thing?.kind === 'character' || hit.dist > dist - 0.2;
      this.lastSees = sees;
    }
    this.unseen = sees ? 0 : this.unseen + dt;
    const watching = ['standing', 'walking', 'stumble', 'held', 'airborne'].includes(ctl.state);
    if (sees && watching) {
      this.lookTarget.copy(_cam);
      ctl.lookAt = this.lookTarget;
    } else if (this.unseen > ATTENTION.memory || !watching) ctl.lookAt = null;

    // being looked at, standing: a smile, and a laugh the first time
    camera.getWorldDirection(_fwd);
    const lookedAt = sees && _fwd.angleTo(_to) < THREE.MathUtils.degToRad(ATTENTION.lookedAt);
    this.watched = lookedAt ? this.watched + dt : Math.max(0, this.watched - dt * 2);
    if (ctl.state === 'standing' && this.watched > ATTENTION.smileAfter) {
      this.face.set('smile', 1);
      if (!this.laughed) this.laughed = this.voice.say('heh', this.eyes, 0.8);
    } else if (this.watched < 0.5) {
      this.face.set('smile', 0);
      if (this.watched === 0) this.laughed = false;
    }

    // tugged while standing: annoyed
    const tugged = physics.holding?.kind === 'character' && ctl.state !== 'held';
    if (tugged && !this.tugged) {
      this.face.set('annoyed', 0.8);
      this.voice.say('hey', this.eyes, 0.8);
    } else if (!tugged && this.tugged) this.face.set('annoyed', 0, 0);
    this.tugged = tugged;

    return this.face.update(dt, ctl.gaze, this.voice.mouth(), physics.characterAwake || this.voice.mouth() > 0);
  }
}

const _cam = new THREE.Vector3();
const _to = new THREE.Vector3();
const _ndc = new THREE.Vector3();
const _dir = new THREE.Vector3();
const _fwd = new THREE.Vector3();

/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** '1' ships the ragdoll character (?character) in a build; dev always has it. */
  readonly VITE_CHARACTER?: string;
}

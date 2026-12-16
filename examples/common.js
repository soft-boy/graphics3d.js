// Shared by the examples: fly-around controls.
import "../graphics3d.js";

/** W/S move, A/D strafe, arrow keys look around. Call this from your update function. */
export function flyControls(speed = 0.15, turn = 1.5) {
  if (isKeyPressed("w")) moveCameraForward(speed, { flat: true });
  if (isKeyPressed("s")) moveCameraBackward(speed, { flat: true });
  if (isKeyPressed("a")) strafeCameraLeft(speed, { flat: true });
  if (isKeyPressed("d")) strafeCameraRight(speed, { flat: true });
  if (isKeyPressed("left")) adjustCameraRotation(turn, 0, 0);
  if (isKeyPressed("right")) adjustCameraRotation(-turn, 0, 0);
  if (isKeyPressed("up")) adjustCameraRotation(0, turn * 0.7, 0);
  if (isKeyPressed("down")) adjustCameraRotation(0, -turn * 0.7, 0);
}

# graphics3d.js

A single-file JavaScript library for making simple interactive 3D animations and games in the
browser, rendered with WebGPU. No build step and no dependencies.

**[Live demo](https://soft-boy.github.io/graphics3d.js/)** (needs a browser with WebGPU: current Chrome, Edge or Safari)

It implements the `graphics3d` API designed by Andrew Merrill for teaching
([original documentation](https://inside.catlin.edu/site/compsci/resources/python/graphics/PythonGraphics3D.html)).
The original is a Python library on Pygame and OpenGL; this is a fresh implementation of the
same functions for the web, so a program written for the original translates almost line for
line.

![Shapes, lighting, textures and a 2D overlay](docs/01_shapes.png)

```html
<script type="module">
import "./graphics3d.js";

await makeGraphicsWindow(800, 600);

function startWorld(world) {
  world.earth = Sphere3D(3, 36, { colors: ["red", "blue"] });
  world.angle = 0;
}

function updateWorld(world) {
  world.angle += 1;
}

function drawWorld(world) {
  draw3D(world.earth, 0, 0, -10, 0, world.angle, 0);
}

runGraphics(startWorld, updateWorld, drawWorld);
</script>
```

## Contents

- [Run it](#run-it)
- [How a program is structured](#how-a-program-is-structured)
- [Coming from the Python version](#coming-from-the-python-version)
- [Examples](#examples)
- [API reference](#api-reference)
- [Differences from the original library](#differences-from-the-original-library)
- [How it works](#how-it-works)
- [Credits](#credits)

## Run it

You need a browser with WebGPU: current Chrome, Edge or Safari, or Firefox on the platforms
where it has shipped.

Pages that use JavaScript modules must be served over HTTP, not opened as files. Any static
server works:

```bash
git clone git@github.com:soft-boy/graphics3d.js.git
cd graphics3d.js
python3 -m http.server 8000
```

Then open `http://localhost:8000`. The front page shows the spinning sphere above and links to
the examples.

To use the library in your own project, copy `graphics3d.js` next to your page and import it.

## How a program is structured

Every program calls `await makeGraphicsWindow(...)` first and `runGraphics` last, and supplies
three functions. Each receives the same `world` object, which is yours to store anything on.

| Function | Called | Purpose |
|---|---|---|
| start | once | build models, set the camera and lights, register listeners |
| update | every frame | move things, read the keyboard and mouse |
| draw | every frame | call `draw3D` and `draw2D` |

Conventions:

- **Coordinates.** X is right, Y is up, and the camera looks down the negative Z axis.
- **Angles** are in degrees. Positive angles rotate counter-clockwise.
- **Colors** are a name (`"crimson"`, any CSS color name) or an `[r, g, b]` array of numbers
  from 0.0 to 1.0. A fourth number sets the opacity.
- **2D coordinates** are in CSS pixels from the top-left corner of the canvas.
- **Esc** stops the animation.

`import "./graphics3d.js"` defines every function as a global, like Python's
`from graphics3d import *`. If you would rather not have globals, set
`globalThis.GRAPHICS3D_NO_GLOBALS = true` first and use named imports:
`import { makeGraphicsWindow, Sphere3D } from "./graphics3d.js"`.

## Coming from the Python version

| Python | JavaScript |
|---|---|
| `makeGraphicsWindow(800, 600)` | `await makeGraphicsWindow(800, 600)` |
| `Sphere3D(3, 36, colors=["red", "blue"])` | `Sphere3D(3, 36, { colors: ["red", "blue"] })` |
| `draw3D(model, scale=2)` | `draw3D(model, { scale: 2 })` |
| `(1, 0, 0)` tuples for points and colors | `[1, 0, 0]` arrays |
| `colors={3: "red", 4: "blue"}` | `{ colors: { 3: "red", 4: "blue" } }` |
| `None` | `null` |

Arguments can always be given by position, exactly as in Python. Named arguments go in one
object at the end of the call.

Files load in the background in a browser. A model, texture or image made from a file can be
used straight away: a model is invisible, a textured shape is white, and an image is skipped
until its file arrives. To wait instead, every one of them has a `ready` promise, and the start
function may be `async`:

```js
async function startWorld(world) {
  world.ship = ObjModel3D("models/ship.obj");
  await world.ship.ready;
}
```

## Examples

Each page in `examples/` stands on its own. With the server running, open for example
`http://localhost:8000/examples/01_shapes.html`.

| Page | Shows | Controls |
|---|---|---|
| `01_shapes.html` | every shape type, lighting, textures, thick lines, wire frame, 2D overlay | W/A/S/D and arrows fly |
| `02_viewports_fog.html` | two views of one scene, with fog | left/right slide the box, F toggles fog |
| `03_model_files.html` | an OBJ model with materials, a Collada model, textured boxes | W/A/S/D and arrows fly |
| `04_lines_and_sky.html` | a line grid, a sky dome, raw triangles, the transformation stack | W/A/S/D and arrows walk |
| `05_many_models.html` | thousands of models per frame with a live frame rate | up/down change the count |
| `06_canvas_and_images.html` | all the 2D drawing functions, images, a canvas as a live texture | none |
| `07_selection.html` | clicking on objects to identify them | mouse |

| | |
|---|---|
| ![Viewports and fog](docs/02_viewports_fog.png) | ![Model files](docs/03_model_files.png) |
| ![Lines and sky](docs/04_lines_and_sky.png) | ![Many models](docs/05_many_models.png) |
| ![Canvas and images](docs/06_canvas_and_images.png) | ![Selection](docs/07_selection.png) |

## API reference

This is a summary. The
[original documentation](https://inside.catlin.edu/site/compsci/resources/python/graphics/PythonGraphics3D.html)
describes every argument in detail and applies here except where
[noted below](#differences-from-the-original-library). Defaults are shown as `name = value`;
pass them by position or by name in a trailing object.

### Window and main loop

| Function | Description |
|---|---|
| `await makeGraphicsWindow(width, height, fullscreen = false)` | Create the canvas. Call this first. Options `canvas` (use an existing `<canvas>`) and `parent` (where to add a new one). |
| `runGraphics(start, update, draw)` | Run the animation. Call this last. Returns a promise that resolves when the animation ends. |
| `endGraphics()` | Stop the animation. |
| `getWindowWidth()`, `getWindowHeight()` | Canvas size in CSS pixels. |
| `getScreenSize()`, `getAllScreenSizes()` | Canvas size, and the screen's resolution. |
| `setBackground(color)` | Background color. |
| `setWindowTitle(title)` | Page title. |
| `getWorld()` | The world object. |
| `saveScreenShot(filename)` | Download the last frame as a PNG or JPEG. |

### Models

Each of these returns a model to pass to `draw3D`. Shapes take either `colors` (an array used
tile by tile) or `texture` (an image URL, a loaded texture's alias, or a `Canvas2D`).

| Model | Description |
|---|---|
| `Sphere3D(radius, detailLevel = 12, colors, texture, textureTiles)` | Sphere. |
| `Hemisphere3D(radius, detailLevel = 12, ...)` | Upper half of a sphere; useful as a sky dome. |
| `Ellipsoid3D(xradius, yradius, zradius, detailLevel = 12, ...)` | Ellipsoid. |
| `Cylinder3D(height, radius, slices = 6, wedges = 12, ...)` | Hollow cylinder around the Y axis. |
| `Cone3D(height, radius, slices = 6, wedges = 12, ...)` | Hollow cone, point at the origin, opening upward. |
| `Torus3D(majorRadius, minorRadius, slices = 12, wedges = 8, ...)` | Ring lying flat in the XZ plane. |
| `Box3D(width = 1, height = 1, depth = 1, colors, texture)` | Box. Colors go top, bottom, front, right, back, left. |
| `Rect3D(width = 1, height = 1, colors, texture, textureRepeat = 1)` | Flat rectangle in the XY plane. |
| `Polyhedron3D(name, colors, texture)` | Uniform polyhedron; see `getPolyhedraList()`. `colors` may be an object from edge count to color. |
| `Lines3D(vertices, color = "white", width = 1)` | Line segments, two vertices each. |
| `Triangles3D(vertices, colors, texture)` | Raw triangles, three vertices each. |
| `CustomPolygons3D(vertices, faces, colors, texture)` | Polygons given as arrays of vertex indices. |
| `Terrain3D(heights, cellSize = 1, colors, texture, textureRepeat = 1)` | Surface from a grid of heights. |
| `ObjModel3D(url, color = "gray", translate = [0, 0, 0], stats = true)` | Wavefront OBJ file, with its MTL materials and textures. |
| `ColladaModel3D(url, stats = false)` | Collada `.dae` file. |

### Drawing and transformations

| Function | Description |
|---|---|
| `draw3D(model, x = 0, y = 0, z = 0, anglex = 0, angley = 0, anglez = 0, scale = 1)` | Draw a model. |
| `translateAxes(x, y, z)` | Move the axes for everything drawn afterwards. |
| `rotateXAxis(angle)`, `rotateYAxis(angle)`, `rotateZAxis(angle)` | Rotate the axes. |
| `rotateAroundVector(angle, x, y, z)` | Rotate the axes around a vector. |
| `endTransformation()` | Undo the most recent transformation. All are undone at the end of each frame. |
| `setWireFrame(wireframe, width = 1)` | Draw models as wire meshes. |
| `setFieldOfView(degrees)` | Vertical field of view (default 45). |
| `setClipRange(nearClip, farClip)` | Nearest and farthest visible distances (default 0.1 and 1000). |

### Textures

| Function | Description |
|---|---|
| `loadTexture(textureName, alias = null, scale = null, tiles = null)` | Load a texture to give it an alias, a size, or a repeat count. Optional: shapes load URLs on their own. |
| `setTexture(model, textureName)` | Apply a loaded texture to a model. |
| `updateTexture(model, texture)` | Replace a model's texture image with a URL or a `Canvas2D`. |

### Lighting and fog

With no lights, models are drawn in their full colors. Calling `addLight` or `setAmbientLight`
switches lighting on.

| Function | Description |
|---|---|
| `addLight(x, y, z, intensity = 1)` | Add a point light (up to 8). |
| `setAmbientLight(intensity = 0.3)` | Background light level. |
| `removeAllLights()` | Remove the lights added with `addLight`. |
| `makeFog(density = 0.05, color = "white", mode = 1)` | Add fog. Mode 1 thickens quickly, mode 2 gradually. |
| `removeFog()` | Remove fog. |
| `getFogRange(visibility = 0.005)` | Distance beyond which objects are hidden by fog. |

### Camera

The camera has a position and three angles: heading (around Y), pitch (around X) and roll
(around Z).

| Function | Description |
|---|---|
| `setCameraPosition(x, y, z)`, `adjustCameraPosition(x, y, z)`, `getCameraPosition()` | Position. |
| `setCameraRotation(heading, pitch, roll)`, `adjustCameraRotation(...)`, `getCameraRotation()` | Orientation. |
| `moveCameraForward(distance, flat = false)`, `moveCameraBackward(...)` | Move along the view direction. `flat` stays level. |
| `strafeCameraLeft(distance, flat = false)`, `strafeCameraRight(...)` | Move sideways. |
| `moveCamera(distance, headingOffset = 0, pitchOffset = 0, flat = false)` | Move at an angle to the view direction. |

### Viewports

| Function | Description |
|---|---|
| `createViewport(label, x, y, width, height)` | Define a rectangular region of the canvas with its own camera. |
| `useViewportCamera(label)` | Camera functions now affect this viewport. |
| `useViewport(label)` | Drawing now goes to this viewport. |
| `getViewportWidth()`, `getViewportHeight()` | Size of the current viewport. |

### 2D canvases, text and images

A canvas is an overlay drawn in front of the 3D scene, for scores, crosshairs and so on.

| Function | Description |
|---|---|
| `Canvas2D(width, height, opacity = 0.8)` | Create a canvas. |
| `draw2D(canvas, x, y)` | Draw a canvas on the screen. |
| `clearCanvas2D(canvas, color = "clear")` | Clear a canvas. |
| `drawPoint2D`, `drawLine2D`, `drawRectangle2D`, `fillRectangle2D` | Points, lines and rectangles. |
| `drawCircle2D`, `fillCircle2D`, `drawEllipse2D`, `fillEllipse2D` | Circles and ellipses, positioned by their center. |
| `drawPolygon2D`, `fillPolygon2D` | Polygons from an array of points. |
| `drawString2D(canvas, text, x, y, size = 30, color, bold, italic, font)` | Draw text; returns its `[width, height]`. |
| `sizeString(text, size = 30, bold, italic, font)` | Measure text without drawing it. |
| `getFontList()`, `setDefaultFont(font, size)` | Font names that work almost everywhere; the font used when none is given. |
| `loadImage(url)`, `getImageWidth(image)`, `getImageHeight(image)` | Load an image. |
| `drawImage2D(canvas, image, x, y, rotate = 0, scale = 1, flipHorizontal, flipVertical)` | Draw an image centered on a point. |
| `resizeImage(image, width, height)`, `saveImage(image, filename)` | Resize an image; download one. |

### Keyboard

Key names are strings such as `"a"`, `"space"`, `"left"`, `"f1"` and `"left shift"`.

| Function | Description |
|---|---|
| `isKeyPressed(key)` | Whether a key is held down right now. |
| `onKeyPress(listener, key)`, `onKeyRelease(listener, key)` | Call `listener(world)` for one key. |
| `onAnyKeyPress(listener)`, `onAnyKeyRelease(listener)` | Call `listener(world, key)` for every key. |
| `sameKeys(key1, key2)`, `getKeyName(key)` | Compare and name the keys passed to listeners. |

### Mouse

| Function | Description |
|---|---|
| `getMousePosition()`, `getMouseButton(button)` | Current position and button state (1 left, 2 middle, 3 right). |
| `onMousePress(listener)`, `onMouseRelease(listener)` | `listener(world, x, y, button)`. |
| `onMouseMotion(listener)` | `listener(world, x, y, dx, dy, button1, button2, button3)`. |
| `onWheelForward(listener)`, `onWheelBackward(listener)` | `listener(world, x, y)`. |
| `hideMouse()`, `showMouse()` | Hide and show the cursor over the canvas. |
| `lockMouse()`, `unlockMouse()` | Capture the mouse for mouse-look (see the differences below). |

### Selection and feedback

| Function | Description |
|---|---|
| `setSelectionLabel(model, label)` | Tag a model. The label can be any value. |
| `getSelectedObject(x, y)` | Label of the front-most model at a pixel, or `null`. |
| `getPixelColor(x, y)` | `[r, g, b]` of a pixel in the last frame, each 0 to 255. |
| `getPixelDistance(x, y)` | Distance from the camera to what was drawn at a pixel. |
| `enableSelection()`, `disableSelection()` | Accepted for compatibility; selection is always available. |

### Sound

| Function | Description |
|---|---|
| `loadSound(url, volume = 1)`, `playSound(sound, repeat = false)`, `stopSound(sound)` | Short clips; several can play at once. |
| `loadMusic(url, volume = 1)`, `playMusic(repeat = false)`, `stopMusic()` | One music track at a time. |

### Game controllers

| Function | Description |
|---|---|
| `numGameControllers()` | Number of connected controllers. |
| `gameControllerStickAxis(axis, device = 0)` | Stick position from -1.0 to 1.0. `axis` is a number or name. |
| `gameControllerButton(button, device = 0)` | Whether a button (numbered from 1) is pressed. |
| `gameControllerDPadX(dpad = 0, device = 0)`, `gameControllerDPadY(...)` | D-pad state: -1, 0 or 1. |
| `onGameControllerStick`, `onGameControllerButtonPress`, `onGameControllerButtonRelease`, `onGameControllerDPad` | Event listeners. |
| `gameControllerSetDeadZone(deadzone)`, `gameControllerGetStickAxesNames()`, `gameControllerSetStickAxesNames(names)` | Configuration. |

### Time

| Function | Description |
|---|---|
| `onTimer(listener, interval)` | Call `listener(world)` every `interval` milliseconds. |
| `getElapsedTime()`, `resetTime()` | Milliseconds since the animation started. |
| `setFrameRate(framerate)` | Target frames per second (default 60). |
| `getActualFrameRate()`, `displayFPS(interval)` | Measure the real frame rate; log it to the console every `interval` seconds. |

### Math and lists

| Function | Description |
|---|---|
| `convertToComponents3D(heading, pitch, length)` | Angles to an `[x, y, z]` vector. |
| `convertToAngles3D(x, y, z)` | Vector to `[heading, pitch]`. |
| `convertToComponents2D(heading, length)`, `convertToAngle2D(x, z)` | The same on the flat XZ plane. |
| `getColorsList()`, `getPolyhedraList()` | Available color and polyhedron names. |

## Differences from the original library

Most of these come from running inside a web page.

- **Loading is asynchronous.** See [Coming from the Python version](#coming-from-the-python-version).
- **Frame rate** cannot exceed the display's refresh rate, and browsers pause animation in
  background tabs.
- **Moving the mouse.** A page cannot move the pointer, so `moveMouse` does nothing. For
  mouse-look, call `lockMouse()` from a click or key listener: the pointer is hidden and
  `onMouseMotion` keeps reporting `dx` and `dy` with no screen edges.
- **Sound** will not play until the user has clicked or pressed a key on the page. The formats
  that play are the ones the browser supports.
- **Saving files.** `saveScreenShot` and `saveImage` download the file instead of writing it to
  a folder.
- **Fonts.** A page cannot list installed fonts, so `getFontList` returns a short list of
  common ones. Any CSS font name can be passed to `drawString2D`.
- **Fullscreen** fills the browser window and follows it when it is resized.
- **Key codes.** The values passed to any-key listeners are `KeyboardEvent.code` strings such
  as `"KeyA"`. Use `sameKeys` and `getKeyName` instead of comparing them yourself.
- **Game controllers** use the browser Gamepad API, which only reports a controller after one
  of its buttons has been pressed.
- **Polyhedra.** 24 are available, including every convex one the original lists. Three star
  polyhedra are missing: great ditrigonal icosidodecahedron, great icosicosidodecahedron and
  great rhombicuboctahedron.
- **Wire frame width.** `setWireFrame(true, 5)` accepts the width but always draws lines one
  pixel wide. `Lines3D` widths do work.
- **Lights** are limited to 8.
- **`getOpenGLVersion()`** returns a description of the WebGPU adapter.
- **Collada** support covers single `.dae` files: geometry, node transforms, and diffuse colors
  and textures. Zip archives are not supported.
- **Selection** works on models made of triangles. Lines cannot be selected.
- **High-density displays.** Sizes and coordinates are in CSS pixels, and everything is
  rendered at the display's full pixel density.

Sound, fullscreen mode, game controllers, pointer lock and file downloads are implemented but
have not been tested.

## How it works

Everything is in `graphics3d.js`.

- **Canvas and input.** `makeGraphicsWindow` creates a `<canvas>` with a WebGPU context and
  attaches keyboard and mouse listeners. `runGraphics` runs on `requestAnimationFrame`.
- **Models.** Each model is one or more vertex buffers of position, normal, texture coordinate
  and color, built once when the model is created.
- **Drawing.** `draw3D` does not draw immediately. It computes the model's matrix and appends
  a 256-byte record to a per-frame storage buffer. Consecutive draws of the same model are
  merged into one instanced draw call.
- **Shading.** One pair of WGSL shaders handles models, lines and canvases. Lighting is
  per-pixel and two-sided, fog is computed from view depth, and the scene is rendered with 4x
  multisampling.
- **Lines** are expanded into screen-space quads in the vertex shader, so they can be any
  width and are clipped correctly when they cross the camera.
- **Canvases** are ordinary 2D canvases, copied into textures when they change.
- **Selection and distance.** `getSelectedObject` and `getPixelDistance` cast a ray from the
  camera through the pixel and intersect it with the triangles drawn in the last frame, so
  they answer immediately without reading anything back from the GPU.

## Credits

The `graphics3d` API was designed and first implemented by Andrew Merrill at Catlin Gabel
School. This repository is an independent implementation of that API for WebGPU.

// Leica BOX 18x24 prototype: three.js viewer.
// One WebGPU renderer does two things: a real-time view (image-based light from the Blender studio, baked
// occlusion, baked floor shadow) and a path traced view (three-gpu-pathtracer) of the same scene.
// Axes: three (x, y, z) = Blender (x, z, -y). Units: metres. The camera front looks along +Z.
import * as THREE from 'three/webgpu';
import { texture, uniform } from 'three/tsl';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { EXRLoader } from 'three/addons/loaders/EXRLoader.js';
import { RectAreaLightTexturesLib } from 'three/addons/lights/RectAreaLightTexturesLib.js';

// ---- numbers that come from the Blender scene (scripts/render.py, scripts/web_assets.py)
// view: azimuth from the front, elevation (degrees), distance (m), target in Blender axes
const VIEWS = {
	closed: {
		hero: [ 'Hero', 7, 6, 0.50, [ 0.0, - 0.012, 0.031 ] ],
		front34: [ 'Front ¾', - 36, 30, 0.47, [ 0.0, - 0.012, 0.036 ] ],
		back34: [ 'Back ¾', 207, 30, 0.44, [ 0.0, 0.0, 0.030 ] ],
		side: [ 'Side', 90, 0.5, 0.44, [ 0.0, - 0.012, 0.033 ] ],
		top: [ 'Top', 180, 72, 0.44, [ 0.0, - 0.012, 0.045 ] ],
		plate: [ 'Name plate', - 4, 2, 0.30, [ 0.0, - 0.022, 0.055 ] ],
		lens: [ 'Lens', 22, 10, 0.26, [ 0.004, - 0.04, 0.03 ] ],
		dial: [ 'Dial', 180, 62, 0.26, [ 0.0, 0.0, 0.068 ] ],
		backdet: [ 'Back door', 190, 22, 0.27, [ 0.004, 0.019, 0.047 ] ],
	},
	open: {
		open: [ 'All parts', 192, 24, 0.80, [ 0.018, - 0.01, 0.040 ] ],
		gate: [ 'Film gate', 180, 60, 0.36, [ 0.0, - 0.025, 0.07 ] ],
	},
};
const FOCAL_MM = 100, FILM_MM = 36;
const FLOOR_RADIANCE = 1.04;			// the lit studio floor without the model
const FLOOR_ALBEDO = 0.85;
// Dark theme: a matt, near-black floor and backdrop. The studio lights stay as they are.
// The tone curve makes dark values darker (0.044 comes out as about #1d1d1d).
const DARK_RADIANCE = 0.044;
const DARK_ALBEDO = FLOOR_ALBEDO * DARK_RADIANCE / FLOOR_RADIANCE;
// The path traced floor gets darker far from the lights. This backdrop has the tone of the far floor, so that no
// horizon line shows (measured: the far floor comes out as #0c0c0c).
const DARK_PT_BACKDROP = 0.024;
const TOP_LIGHT = { pos: [ 0.05, 0.95, 0.10 ], target: [ 0, 0.03, 0 ], size: 0.65, radiance: 5.1 };
const TOP_DIM = 0.28, TOP_DIM_FROM = 40, TOP_DIM_TO = 60;	// looking down, the flat top cover mirrors the top softbox
const SHADOW_SIZE = 0.6;
const PARTS = [ 'LeicaBOX_Body', 'LeicaBOX_Door', 'LeicaBOX_BasePlate', 'LeicaBOX_Cassette_Supply', 'LeicaBOX_Cassette_TakeUp' ];
const PT_MAX_SAMPLES = 3000;
// With the noise filter on, the tracer stops here and Open Image Denoise cleans the picture.
const PT_DENOISE_SAMPLES = 256;
const OIDN_WEIGHTS = './assets/oidn/rt_hdr_alb_nrm.tza';
const modelUrl = { '4k': 'export/leica_box_worn_web_4k.glb', '8k': 'export/leica_box_worn_web_8k.gltf' };

const $ = id => document.getElementById( id );
const canvas = $( 'view' ), statusEl = $( 'status' ), loadingEl = $( 'loading' ), loadingText = $( 'loading-text' ), loadingBar = $( 'loading-bar' );
const reducedMotion = matchMedia( '(prefers-reduced-motion: reduce)' );
const DEG = Math.PI / 180;

const state = { tex: '4k', pose: 'closed', mode: 'live', follow: true, lightOffset: 0, spin: false, view: 'hero', denoise: true, theme: 'light' };
let renderer, scene, camera, controls, rig, topLight, envTexture, envDark = null, floorColor;
let model = null, parts = {}, poseMoves = null, aoOpen = {}, shadowPlanes = {}, ptFloor;
let pathTracer = null, ptReady = false, ptBusy = false, ptSamples = 0, ptDone = false, denoiser = null, ptDenoising = false;
let needsRender = true, tween = null, lightAngle = NaN, topLevel = NaN;

function setStatus( text ) {

	statusEl.textContent = text;

}

function setLoading( text, fraction ) {

	if ( text === null ) {

		loadingEl.hidden = true;
		return;

	}

	loadingEl.hidden = false;
	loadingText.textContent = text;
	if ( fraction === undefined ) loadingBar.removeAttribute( 'value' );
	else loadingBar.value = fraction;

}

// share of the view that the controls panel covers: [ from the right, from the bottom ]
// (a side panel on wide screens, a bottom sheet on narrow ones)
function panelShare() {

	const panel = $( 'controls' );
	if ( panel.hidden || ! canvas.clientWidth ) return [ 0, 0 ];
	const r = panel.getBoundingClientRect();
	if ( matchMedia( '(max-width: 52rem)' ).matches ) return [ 0, Math.min( 0.6, ( canvas.clientHeight - r.top ) / canvas.clientHeight ) ];
	return [ Math.min( 0.6, ( canvas.clientWidth - r.left ) / canvas.clientWidth ), 0 ];

}

// Blender (x, y, z) -> three (x, z, -y)
const b2t = ( [ x, y, z ] ) => new THREE.Vector3( x, z, - y );

function viewPose( name ) {

	const [ , az, el, dist, target ] = VIEWS[ state.pose ][ name ];
	// keep the framing of the stills (3:2) when the window is narrower than that
	// (the film is 36 mm across the full view width, or 36 mm high when the view is taller than wide)
	const aspect = camera.aspect, [ px, py ] = panelShare();
	const filmW = aspect >= 1 ? FILM_MM : FILM_MM * aspect, filmH = filmW / aspect;
	const fit = Math.max( FILM_MM / ( filmW * ( 1 - px ) ), FILM_MM / 1.5 / ( filmH * ( 1 - py ) ) );
	return { az: az * DEG, el: el * DEG, dist: dist * fit, target: b2t( target ) };

}

function placeCamera( p ) {

	const c = Math.cos( p.el );
	camera.position.set( p.target.x + p.dist * Math.sin( p.az ) * c, p.target.y + p.dist * Math.sin( p.el ), p.target.z + p.dist * Math.cos( p.az ) * c );
	controls.target.copy( p.target );
	controls.update();
	cameraMoved();

}

function currentPose() {

	const d = camera.position.clone().sub( controls.target );
	const dist = d.length();
	return { az: Math.atan2( d.x, d.z ), el: Math.asin( THREE.MathUtils.clamp( d.y / dist, - 1, 1 ) ), dist, target: controls.target.clone() };

}

function goToView( name, instant = false ) {

	state.view = name;
	const to = viewPose( name );
	if ( instant || reducedMotion.matches ) {

		tween = null;
		placeCamera( to );
		return;

	}

	const from = currentPose();
	// shortest way round
	to.az = from.az + ( ( to.az - from.az + Math.PI ) % ( 2 * Math.PI ) + 2 * Math.PI ) % ( 2 * Math.PI ) - Math.PI;
	tween = { from, to, t0: performance.now(), ms: 900 };

}

function stepTween( now ) {

	if ( ! tween ) return;
	const k = Math.min( 1, ( now - tween.t0 ) / tween.ms );
	const e = k * k * ( 3 - 2 * k );
	const { from, to } = tween;
	placeCamera( {
		az: from.az + ( to.az - from.az ) * e, el: from.el + ( to.el - from.el ) * e, dist: from.dist + ( to.dist - from.dist ) * e,
		target: from.target.clone().lerp( to.target, e ),
	} );
	if ( k >= 1 ) tween = null;

}

// ---- light: the studio turns with the view (as in the stills), and the top softbox dims when you look down
function updateLight() {

	const p = currentPose();
	const angle = ( state.follow ? p.az : 0 ) + state.lightOffset * DEG;
	const elDeg = p.el / DEG;
	const s = THREE.MathUtils.smoothstep( elDeg, TOP_DIM_FROM, TOP_DIM_TO );
	const level = state.pose === 'closed' ? 1 + ( TOP_DIM - 1 ) * s : 1;
	let changed = false;
	if ( ! ( Math.abs( angle - lightAngle ) < 0.002 ) ) {

		lightAngle = angle;
		rig.rotation.y = angle;
		scene.environmentRotation.y = angle;
		changed = true;

	}

	if ( ! ( Math.abs( level - topLevel ) < 0.005 ) ) {

		topLevel = level;
		topLight.intensity = TOP_LIGHT.radiance * level;
		changed = true;

	}

	if ( changed && ptReady ) {

		rig.updateMatrixWorld( true );
		pathTracer.updateEnvironment();
		pathTracer.updateLights();
		ptRestarted();

	}

}

function cameraMoved() {

	needsRender = true;
	updateLight();
	if ( ptReady ) {

		pathTracer.updateCamera();
		ptRestarted();

	}

}

// ---- model
function disposeModel( root ) {

	const seen = new Set();
	root.traverse( o => {

		if ( ! o.isMesh ) return;
		o.geometry.dispose();
		for ( const m of [].concat( o.material ) ) {

			for ( const v of Object.values( m ) ) if ( v && v.isTexture && ! seen.has( v ) ) {

				seen.add( v );
				v.dispose();

			}

			m.dispose();

		}

	} );

}

async function loadModel( tag ) {

	setLoading( `Loading the model (${ tag.toUpperCase() } textures)…`, 0 );
	// A file host with a size limit gets the 8K set as a `.gltf` with its textures in separate files:
	// tools/build_site.mjs makes that and changes `modelUrl` in its copy of this file. The progress then counts
	// files, not bytes.
	const manager = new THREE.LoadingManager();
	const split = modelUrl[ tag ].endsWith( '.gltf' );
	if ( split ) manager.onProgress = ( url, loaded, total ) => setLoading( `Loading the model (${ tag.toUpperCase() } textures): file ${ loaded } of ${ total }`, loaded / total * 0.9 );
	const gltf = await new GLTFLoader( manager ).loadAsync( modelUrl[ tag ], e => {

		if ( ! e.total || split ) return;
		if ( e.loaded < e.total ) setLoading( `Loading the model (${ tag.toUpperCase() } textures): ${ Math.round( e.loaded / 1e6 ) } of ${ Math.round( e.total / 1e6 ) } MB`, e.loaded / e.total * 0.9 );
		else setLoading( 'Preparing the textures…', 0.95 );

	} );
	const root = gltf.scene;
	const maxAniso = renderer.getMaxAnisotropy();
	const found = {};
	root.updateMatrixWorld( true );
	for ( const name of PARTS ) {

		const node = root.getObjectByName( name );
		if ( ! node ) throw new Error( `The model has no part "${ name }"` );
		const mats = [];
		node.traverse( o => {

			if ( ! o.isMesh ) return;
			for ( const m of [].concat( o.material ) ) {

				for ( const v of Object.values( m ) ) if ( v && v.isTexture ) v.anisotropy = maxAniso;
				if ( m.aoMap ) mats.push( { material: m, aoClosed: m.aoMap } );

			}

		} );
		node.matrixAutoUpdate = false;
		found[ name ] = { node, closed: node.matrix.clone(), mats };

	}

	if ( model ) {

		scene.remove( model );
		disposeModel( model );
		for ( const t of Object.values( aoOpen ) ) t.dispose();

	}

	aoOpen = {};
	model = root;
	parts = found;
	scene.add( model );
	state.tex = tag;
	await applyPose();

}

async function loadOpenOcclusion() {

	const loader = new THREE.TextureLoader();
	const maxAniso = renderer.getMaxAnisotropy();
	await Promise.all( PARTS.filter( n => ! aoOpen[ n ] ).map( async name => {

		const t = await loader.loadAsync( `export/textures_worn_web_${ state.tex }/${ name }_ao_open.png` );
		t.flipY = false;							// glTF texture coordinates
		t.colorSpace = THREE.NoColorSpace;
		t.wrapS = t.wrapT = THREE.RepeatWrapping;
		t.anisotropy = maxAniso;
		aoOpen[ name ] = t;

	} ) );

}

async function applyPose() {

	const open = state.pose === 'open';
	if ( open ) {

		if ( ! poseMoves ) {

			// export/pose_open.json: 4x4 matrices in Blender axes that move closed-pose points to the open pose
			const json = await ( await fetch( 'export/pose_open.json' ) ).json();
			const C = new THREE.Matrix4().set( 1, 0, 0, 0, 0, 0, 1, 0, 0, - 1, 0, 0, 0, 0, 0, 1 );
			const Ci = C.clone().invert();
			poseMoves = {};
			for ( const name of PARTS ) {

				const m = new THREE.Matrix4().set( ...json.parts[ name ].flat() );
				poseMoves[ name ] = C.clone().multiply( m ).multiply( Ci );

			}

		}

		await loadOpenOcclusion();

	}

	// three.js 0.187 (WebGPU) reads black occlusion when `aoMap` goes straight from one texture to another:
	// the open camera came out with black vulcanite. One drawn frame with no `aoMap` between the two is the cure
	// (measured; a new material version, a material clone or a new texture version did not help).
	let swap = false;
	for ( const name of PARTS ) {

		for ( const m of parts[ name ].mats ) {

			const want = open ? aoOpen[ name ] : m.aoClosed;
			if ( m.material.aoMap === want ) continue;
			m.material.aoMap = null;
			m.material.needsUpdate = true;
			swap = true;

		}

	}

	if ( swap ) renderer.render( scene, camera );

	for ( const name of PARTS ) {

		const p = parts[ name ];
		if ( open ) p.node.matrix.multiplyMatrices( poseMoves[ name ], p.closed );
		else p.node.matrix.copy( p.closed );
		p.node.matrixWorldNeedsUpdate = true;
		for ( const m of p.mats ) {

			m.material.aoMap = open ? aoOpen[ name ] : m.aoClosed;
			m.material.needsUpdate = true;

		}

	}

	model.updateMatrixWorld( true );
	applyVisibility();
	needsRender = true;

}

// The real-time view shows the baked shadow of the pose. The path tracer gets a real floor instead.
// The shadow planes leave the scene (not only `visible = false`): the path tracer also reads the materials of
// hidden meshes, and a node material with a texture made it pack all its textures again on every frame
// (one second per frame, measured with three-gpu-pathtracer 0.0.30).
function applyVisibility() {

	const pt = state.mode === 'pt';
	for ( const [ pose, plane ] of Object.entries( shadowPlanes ) ) {

		if ( ! pt && pose === state.pose ) scene.add( plane );
		else scene.remove( plane );

	}

	ptFloor.visible = pt;
	const radiance = state.theme === 'dark' ? ( pt ? DARK_PT_BACKDROP : DARK_RADIANCE ) : FLOOR_RADIANCE;
	scene.background.setRGB( radiance, radiance, radiance );

}

// ---- theme: light or dark page, with a light or dark floor and backdrop in the 3D view
// The light map holds the white studio floor in its lower half. For the dark theme a copy gets a dark lower half,
// so that chrome mirrors a dark floor in the real-time view, as it does in the path traced view.
function darkFloorEnv( src ) {

	const { data, width, height } = src.image;
	const out = data.slice();
	const channels = data.length / ( width * height );
	const half = src.type === THREE.HalfFloatType;
	const k = DARK_RADIANCE / FLOOR_RADIANCE;
	for ( let y = 0; y < height; y ++ ) {

		// row 0 is straight down, the middle row is the horizon; 3 rows of soft change at the horizon
		const f = k + ( 1 - k ) * THREE.MathUtils.smoothstep( y + 0.5, height / 2 - 1.5, height / 2 + 1.5 );
		if ( f >= 1 ) break;
		for ( let i = y * width * channels, end = i + width * channels; i < end; i += channels ) {

			for ( let c = 0; c < Math.min( channels, 3 ); c ++ ) {

				out[ i + c ] = half ? THREE.DataUtils.toHalfFloat( THREE.DataUtils.fromHalfFloat( data[ i + c ] ) * f ) : data[ i + c ] * f;

			}

		}

	}

	const t = new THREE.DataTexture( out, width, height, src.format, src.type );
	for ( const key of [ 'mapping', 'colorSpace', 'minFilter', 'magFilter', 'wrapS', 'wrapT', 'flipY', 'generateMipmaps' ] ) t[ key ] = src[ key ];
	t.needsUpdate = true;
	return t;

}

async function applyTheme( theme, save = false ) {

	state.theme = theme;
	document.documentElement.dataset.theme = theme;
	document.querySelector( 'meta[name="theme-color"]' ).content = theme === 'dark' ? '#131416' : '#e9e9e7';
	$( 'theme-' + theme ).checked = true;
	if ( save ) try { localStorage.setItem( 'leica-box-theme', theme ); } catch { /* private window: the choice lasts for this visit */ }
	if ( ! scene || ! envTexture ) return;

	const dark = theme === 'dark';
	const radiance = dark ? DARK_RADIANCE : FLOOR_RADIANCE;
	floorColor.value.setRGB( radiance, radiance, radiance );
	applyVisibility();										// sets the backdrop for the theme and the render mode
	if ( dark && ! envDark ) envDark = darkFloorEnv( envTexture );
	scene.environment = dark ? envDark : envTexture;
	const albedo = dark ? DARK_ALBEDO : FLOOR_ALBEDO;
	ptFloor.material.color.setRGB( albedo, albedo, albedo );
	ptFloor.material.roughness = dark ? 1 : 0.5;
	ptFloor.material.specularIntensity = dark ? 0 : 1;		// no bright glare of the studio on the dark floor
	needsRender = true;
	if ( state.mode === 'pt' && pathTracer ) await startPathTracer();

}

// ---- file name of a saved picture: the settings that made it, so each different picture gets its own name.
// Example: leica-box_closed_az325_el12_d620_pt256dn_8k_dk_Lf000_2246x2122_k3f9.png
//   az / el   where the camera is: degrees around the model (0 = front) and above the floor (minus = below)
//   d         distance from the camera to the point it looks at, in mm
//   rt / pt   real time, or path traced with the sample count; "dn" = the noise filter made the picture
//   4k / 8k   texture set
//   lt / dk   light or dark floor and backdrop
//   L / Lf    light angle in degrees; "f" = the lights follow the view
//   last      picture size in pixels, then a 4-letter code of the exact camera place (it also covers a moved view)
function pictureName() {

	const p = currentPose();
	const deg = v => Math.round( v / DEG );
	const pad = ( v, n = 3 ) => String( Math.abs( v ) ).padStart( n, '0' );
	const az = ( deg( p.az ) % 360 + 360 ) % 360;
	const el = deg( p.el );
	const mode = state.mode === 'pt' ? `pt${ ptSamples }${ state.denoise && ptDone ? 'dn' : '' }` : 'rt';
	const light = `L${ state.follow ? 'f' : '' }${ pad( ( ( Math.round( state.lightOffset ) % 360 ) + 360 ) % 360 ) }`;

	// a short code of the exact camera place and aim: two views that round to the same angles still differ here
	let h = 2166136261;
	for ( const v of [ ...camera.position.toArray(), ...p.target.toArray() ] ) {

		h ^= Math.round( v * 1e5 );
		h = Math.imul( h, 16777619 );

	}

	const code = ( h >>> 0 ).toString( 36 ).padStart( 4, '0' ).slice( - 4 );
	return [ 'leica-box', state.pose, `az${ pad( az ) }`, `el${ el < 0 ? '-' : '' }${ pad( el, 2 ) }`, `d${ Math.round( p.dist * 1000 ) }`,
		mode, state.tex, state.theme === 'dark' ? 'dk' : 'lt', light, `${ canvas.width }x${ canvas.height }`, `k${ code }` ].join( '_' ) + '.png';

}

// ---- path tracing
function ptRestarted() {

	ptSamples = 0;
	ptDone = false;
	ptDenoising = false;

}

function ptTarget() {

	return state.denoise ? PT_DENOISE_SAMPLES : PT_MAX_SAMPLES;

}

// The noise filter: Open Image Denoise (package `oidn-webgpu`), guided by the albedo and normal pictures that the
// tracer makes. It runs one time, when the tracer has stopped at `maxSamples`.
async function applyDenoise() {

	if ( ! pathTracer ) return;
	if ( state.denoise && ! denoiser ) {

		try {

			const [ { OIDNDenoiser }, { initUNetFromURL } ] = await Promise.all( [ import( 'three-gpu-pathtracer/webgpu' ), import( 'oidn-webgpu' ) ] );
			denoiser = new OIDNDenoiser( { initUNetFromURL, auxWeightsUrl: OIDN_WEIGHTS } );
			denoiser.addEventListener( 'error', e => denoiseFailed( e.error ) );

		} catch ( err ) {

			denoiseFailed( err );
			return;

		}

	}

	pathTracer.setDenoiser( state.denoise ? denoiser : null );
	pathTracer.maxSamples = ptTarget();
	ptRestarted();

}

function denoiseFailed( err ) {

	console.error( err );
	state.denoise = false;
	const box = $( 'denoise' );
	box.checked = false;
	box.disabled = true;
	$( 'denoise-hint' ).textContent = 'The noise filter did not start on this device. The picture gets clean by samples only.';
	if ( pathTracer ) {

		pathTracer.setDenoiser( null );
		pathTracer.maxSamples = PT_MAX_SAMPLES;

	}

	ptRestarted();

}

async function startPathTracer() {

	if ( ptBusy ) return;
	ptBusy = true;
	ptReady = false;
	try {

		setStatus( 'Path tracing: building the scene…' );
		if ( ! pathTracer ) {

			const { WebGPUPathTracer } = await import( 'three-gpu-pathtracer/webgpu' );
			pathTracer = new WebGPUPathTracer( renderer );
			pathTracer.maxBounces = 12;
			pathTracer.maxSamples = ptTarget();
			pathTracer.renderDelay = 60;
			pathTracer.minSamples = 2;
			pathTracer.addEventListener( 'progress', e => {

				if ( state.mode !== 'pt' ) return;
				if ( e.stage === 'rendering' && e.samples ) {

					ptSamples = Math.floor( e.samples.avg ?? 0 );
					ptDone = ptDenoising = false;
					setStatus( `Path tracing: ${ ptSamples } of ${ ptTarget() } samples` );

				} else if ( e.stage === 'denoising' ) {

					// one status line for the whole pass: a line for each tile would flood a screen reader
					if ( ! ptDenoising ) setStatus( 'Path tracing: removing the noise…' );
					ptDenoising = true;

				} else if ( e.stage === 'building' || e.stage === 'compiling' ) {

					setStatus( e.stage === 'building' ? 'Path tracing: building the scene…' : 'Path tracing: preparing the graphics card…' );

				}

			} );
			pathTracer.addEventListener( 'complete', () => {

				ptDone = true;
				ptDenoising = false;
				if ( state.mode === 'pt' ) setStatus( `Path tracing: done, ${ ptTarget() } samples${ state.denoise ? ', noise removed' : '' }` );

			} );
			await applyDenoise();

		}

		applyVisibility();
		scene.updateMatrixWorld( true );
		await pathTracer.setScene( scene, camera );
		ptReady = state.mode === 'pt';
		ptRestarted();

	} catch ( err ) {

		console.error( err );
		setStatus( 'Path tracing did not start on this device. The real-time view is on.' );
		$( 'mode-live' ).checked = true;
		state.mode = 'live';
		applyVisibility();

	} finally {

		ptBusy = false;
		needsRender = true;

	}

}

async function setMode( mode ) {

	state.mode = mode;
	const spin = $( 'spin' );
	spin.disabled = mode === 'pt';
	if ( mode === 'pt' ) {

		spin.checked = false;
		state.spin = controls.autoRotate = false;
		await startPathTracer();

	} else {

		ptReady = false;
		applyVisibility();
		setStatus( '' );
		needsRender = true;

	}

}

// ---- set-up
async function init() {

	renderer = new THREE.WebGPURenderer( { canvas, antialias: true, trackTimestamp: true } );
	await renderer.init();
	const webgpu = renderer.backend.isWebGPUBackend === true;
	renderer.setPixelRatio( Math.min( devicePixelRatio, 2 ) );
	renderer.toneMapping = THREE.NeutralToneMapping;		// "Khronos PBR Neutral", the view transform of the Blender stills
	renderer.toneMappingExposure = 1;

	scene = new THREE.Scene();
	scene.background = new THREE.Color().setRGB( FLOOR_RADIANCE, FLOOR_RADIANCE, FLOOR_RADIANCE );

	camera = new THREE.PerspectiveCamera( 14, 1.5, 0.01, 30 );
	camera.filmGauge = FILM_MM;
	controls = new OrbitControls( camera, canvas );
	controls.enableDamping = true;
	controls.dampingFactor = 0.09;
	controls.minDistance = 0.1;
	controls.maxDistance = 1.8;
	controls.minPolarAngle = 0.02;
	controls.maxPolarAngle = Math.PI / 2 - 0.004;			// stay above the floor
	controls.autoRotateSpeed = 1.2;
	controls.addEventListener( 'change', cameraMoved );
	controls.addEventListener( 'start', () => ( tween = null ) );

	// the top softbox as a light of its own (the studio picture holds the five other panels, the tent and the floor)
	THREE.RectAreaLightNode.setLTC( RectAreaLightTexturesLib.init() );
	rig = new THREE.Group();
	topLight = new THREE.RectAreaLight( 0xffffff, TOP_LIGHT.radiance, TOP_LIGHT.size, TOP_LIGHT.size );
	topLight.position.set( ...TOP_LIGHT.pos );
	topLight.lookAt( ...TOP_LIGHT.target );
	rig.add( topLight );
	scene.add( rig );

	resize();
	new ResizeObserver( resize ).observe( canvas );

	setLoading( 'Loading the studio light…' );
	envTexture = await new EXRLoader().loadAsync( 'assets/studio.exr' );
	envTexture.mapping = THREE.EquirectangularReflectionMapping;
	scene.environment = envTexture;

	// floor: the baked shadow (real time) and a real floor (path tracing)
	const texLoader = new THREE.TextureLoader();
	floorColor = uniform( new THREE.Color().setRGB( FLOOR_RADIANCE, FLOOR_RADIANCE, FLOOR_RADIANCE ) );
	for ( const pose of [ 'closed', 'open' ] ) {

		const t = await texLoader.loadAsync( `assets/shadow_${ pose }.png` );
		t.colorSpace = THREE.NoColorSpace;
		t.anisotropy = renderer.getMaxAnisotropy();
		const mat = new THREE.MeshBasicNodeMaterial();
		mat.colorNode = floorColor.mul( texture( t ).r.oneMinus() );	// the file holds the share of light that the model takes away
		const plane = new THREE.Mesh( new THREE.PlaneGeometry( SHADOW_SIZE, SHADOW_SIZE ), mat );
		plane.rotation.x = - Math.PI / 2;							// picture up = Blender +Y = three -Z
		plane.position.y = - 0.0002;
		plane.updateMatrixWorld( true );
		shadowPlanes[ pose ] = plane;							// applyVisibility() puts the right one in the scene

	}

	ptFloor = new THREE.Mesh( new THREE.CircleGeometry( 6, 96 ), new THREE.MeshPhysicalMaterial( { color: new THREE.Color().setRGB( FLOOR_ALBEDO, FLOOR_ALBEDO, FLOOR_ALBEDO ), roughness: 0.5, metalness: 0 } ) );
	ptFloor.rotation.x = - Math.PI / 2;
	ptFloor.position.y = - 0.0002;
	scene.add( ptFloor );
	applyVisibility();
	await applyTheme( state.theme );

	bindUi( webgpu );
	await loadModel( '4k' );
	goToView( 'hero', true );
	setLoading( null );
	renderer.setAnimationLoop( frame );

	// is the 8K set there?
	fetch( modelUrl[ '8k' ], { method: 'HEAD' } ).then( r => r.ok, () => false ).then( ok => {

		if ( ! ok ) {

			$( 'tex-8k' ).disabled = true;
			$( 'tex-hint' ).textContent = 'The 8K set is not on this server.';

		}

	} );

}

function resize() {

	const w = canvas.clientWidth, h = canvas.clientHeight;
	if ( ! w || ! h ) return;
	renderer.setSize( w, h, false );
	camera.aspect = w / h;
	camera.setFocalLength( FOCAL_MM );
	// centre the model in the part of the view that the panel leaves free
	const [ px, py ] = panelShare();
	if ( px || py ) camera.setViewOffset( w, h, Math.round( px * w / 2 ), Math.round( py * h / 2 ), w, h );
	else camera.clearViewOffset();
	needsRender = true;
	if ( ptReady ) {

		pathTracer.updateCamera();
		ptRestarted();

	}

}

function frame( now ) {

	stepTween( now );
	if ( controls.update() ) needsRender = true;
	if ( state.mode === 'pt' && ptReady ) {

		pathTracer.renderSample();

	} else if ( needsRender ) {

		needsRender = false;
		renderer.render( scene, camera );

	}

}

// ---- controls
function fillViews() {

	const box = $( 'views' );
	box.textContent = '';
	for ( const [ key, [ label ] ] of Object.entries( VIEWS[ state.pose ] ) ) {

		const b = document.createElement( 'button' );
		b.type = 'button';
		b.textContent = label;
		b.addEventListener( 'click', () => goToView( key ) );
		box.append( b );

	}

}

function bindUi( webgpu ) {

	fillViews();

	for ( const el of document.querySelectorAll( 'input[name="pose"]' ) ) el.addEventListener( 'change', async () => {

		state.pose = el.value;
		fillViews();
		await applyPose();
		lightAngle = topLevel = NaN;
		goToView( Object.keys( VIEWS[ state.pose ] )[ 0 ] );
		if ( state.mode === 'pt' ) await startPathTracer();
		else setStatus( el.value === 'open' ? 'Open: door up, base plate off, one film cassette out.' : '' );

	} );

	for ( const el of document.querySelectorAll( 'input[name="mode"]' ) ) el.addEventListener( 'change', () => setMode( el.value ) );
	if ( ! webgpu ) {

		$( 'mode-pt' ).disabled = true;
		$( 'mode-hint' ).textContent = 'Path tracing needs WebGPU. This browser gives WebGL only, so the real-time view is the one you get.';

	}

	for ( const el of document.querySelectorAll( 'input[name="theme"]' ) ) el.addEventListener( 'change', () => applyTheme( el.value, true ) );

	const denoiseBox = $( 'denoise' );
	denoiseBox.disabled = ! webgpu;
	denoiseBox.addEventListener( 'change', async () => {

		state.denoise = denoiseBox.checked;
		await applyDenoise();

	} );

	for ( const el of document.querySelectorAll( 'input[name="tex"]' ) ) el.addEventListener( 'change', async () => {

		const was = state.tex;
		for ( const o of document.querySelectorAll( 'input[name="tex"]' ) ) o.disabled = true;
		ptReady = false;
		try {

			await loadModel( el.value );

		} catch ( err ) {

			console.error( err );
			setStatus( `The ${ el.value.toUpperCase() } set did not load.` );
			$( 'tex-' + was ).checked = true;

		}

		setLoading( null );
		for ( const o of document.querySelectorAll( 'input[name="tex"]' ) ) o.disabled = false;
		if ( state.mode === 'pt' ) await startPathTracer();

	} );

	const follow = $( 'follow' ), light = $( 'light' ), lightOut = $( 'light-out' );
	follow.addEventListener( 'change', () => {

		state.follow = follow.checked;
		updateLight();
		needsRender = true;

	} );
	light.addEventListener( 'input', () => {

		state.lightOffset = Number( light.value );
		lightOut.textContent = `${ light.value }°`;
		updateLight();
		needsRender = true;

	} );

	const spin = $( 'spin' );
	spin.addEventListener( 'change', () => {

		state.spin = controls.autoRotate = spin.checked;

	} );

	$( 'reset' ).addEventListener( 'click', () => goToView( Object.keys( VIEWS[ state.pose ] )[ 0 ] ) );

	$( 'save' ).addEventListener( 'click', () => {

		// the picture must be read in the same task that drew it
		if ( state.mode === 'pt' && ptReady ) pathTracer.renderSample();
		else renderer.render( scene, camera );
		canvas.toBlob( blob => {

			if ( ! blob ) return;
			const a = document.createElement( 'a' );
			a.href = URL.createObjectURL( blob );
			a.download = pictureName();
			a.click();
			setTimeout( () => URL.revokeObjectURL( a.href ), 5000 );

		}, 'image/png' );

	} );

	// keyboard on the view
	canvas.addEventListener( 'keydown', e => {

		const p = currentPose();
		const step = e.shiftKey ? 2 : 10;
		if ( e.key === 'ArrowLeft' ) p.az -= step * DEG;
		else if ( e.key === 'ArrowRight' ) p.az += step * DEG;
		else if ( e.key === 'ArrowUp' ) p.el = Math.min( p.el + step / 2 * DEG, 88 * DEG );
		else if ( e.key === 'ArrowDown' ) p.el = Math.max( p.el - step / 2 * DEG, 0.3 * DEG );
		else if ( e.key === '+' || e.key === '=' ) p.dist = Math.max( controls.minDistance, p.dist / 1.12 );
		else if ( e.key === '-' || e.key === '_' ) p.dist = Math.min( controls.maxDistance, p.dist * 1.12 );
		else if ( e.key === 'Home' ) {

			goToView( Object.keys( VIEWS[ state.pose ] )[ 0 ] );
			e.preventDefault();
			return;

		} else return;
		e.preventDefault();
		tween = null;
		placeCamera( p );

	} );

	// the panel is a bottom sheet on narrow screens
	const toggle = $( 'panel-toggle' ), panel = $( 'controls' ), narrow = matchMedia( '(max-width: 52rem)' );
	const setPanel = open => {

		panel.hidden = ! open;
		toggle.setAttribute( 'aria-expanded', String( open ) );
		toggle.textContent = open ? 'Close controls' : 'Controls';

	};
	toggle.addEventListener( 'click', () => {

		setPanel( panel.hidden );
		resize();

	} );
	document.querySelector( '.skip' ).addEventListener( 'click', e => {

		e.preventDefault();
		setPanel( true );
		resize();
		panel.querySelector( 'button, input' ).focus();

	} );
	narrow.addEventListener( 'change', () => {

		setPanel( ! narrow.matches );
		resize();

	} );
	setPanel( ! narrow.matches );
	resize();

}

const systemDark = matchMedia( '(prefers-color-scheme: dark)' );
function savedTheme() {

	try { return localStorage.getItem( 'leica-box-theme' ); } catch { return null; }

}

applyTheme( savedTheme() === 'dark' || savedTheme() === 'light' ? savedTheme() : systemDark.matches ? 'dark' : 'light' );
systemDark.addEventListener( 'change', () => {

	if ( ! savedTheme() ) applyTheme( systemDark.matches ? 'dark' : 'light' );

} );

init().catch( err => {

	console.error( err );
	setLoading( null );
	setStatus( `The viewer did not start: ${ err.message }` );

} );

// for checks from the console
window.leica = { state, get renderer() { return renderer; }, get scene() { return scene; }, get camera() { return camera; }, get pathTracer() { return pathTracer; }, get pt() { return { ready: ptReady, samples: ptSamples, done: ptDone, denoising: ptDenoising }; }, get denoiser() { return denoiser; }, pictureName, goToView };

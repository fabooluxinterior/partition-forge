// Runs the real engine once, keeps only the compiled libraries it used, and precompiles all Python code.
import fs from 'fs'
import path from 'path'
import { fileURLToPath } from 'url'
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), F = root + '/frontend/', E = F + 'public-web/engine/'
const { loadPyodide } = await import(F + 'node_modules/pyodide/pyodide.mjs')
const init = (await import(F + 'node_modules/replicad-opencascadejs/dist/replicad_single.js')).default
const src = fs.readFileSync(root + '/web/kernel.js', 'utf8').replace("'replicad'", `'${F}node_modules/replicad/dist/replicad.js'`)
const tmp = F + '.kernel.tmp.mjs'
fs.writeFileSync(tmp, src)
const { makeKernel } = await import(tmp)
fs.unlinkSync(tmp)
const oc = await init({ wasmBinary: fs.readFileSync(F + 'node_modules/replicad-opencascadejs/dist/replicad_single.wasm'), print() {} })
const py = await loadPyodide({ indexURL: E + 'py/', stdout() {} })
py.registerJsModule('occ_kernel', makeKernel(oc))
await py.loadPackage(['numpy', 'scipy', 'opencv-python', 'scikit-image', 'shapely', 'fonttools', 'pyparsing', 'typing-extensions'], { messageCallback() {} })
py.unpackArchive(new Uint8Array(fs.readFileSync(E + 'app.zip')), 'zip', { extractDir: '/app' })
py.FS.mkdirTree('/s')
for (const f of fs.readdirSync(root + '/samples')) if (f.endsWith('.jpg')) py.FS.writeFile('/s/' + f, fs.readFileSync(root + '/samples/' + f))
const zip = py.runPython(`
import compileall, io, json, os, pathlib, sys, zipfile
os.environ['P2S_ROOT'] = '/tmp/x'
sys.path.insert(0, '/app')
import web
web.warm()
for f in sorted(os.listdir('/s')):
    p = web.create(f, open('/s/' + f, 'rb').read())['id']
    web.call('analyse', p, '')
    g = json.loads(web.call('generate', p, '{"height": 2400}'))
    for k in ('glb', 'obj', 'stl', 'step', 'dxf', 'p2s'):
        web.export(k, json.dumps(dict(model=g['model'], name='x')), None)
used = {os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, '__file__', None) and m.__file__.endswith('.so')}
sp = next(p for p in sys.path if p.endswith('site-packages'))
skip = ('/tests/', 'networkx/', '/__pycache__/', '.dist-info/', 'numpy/_core/include', 'numpy/_core/lib', 'PIL/')
big = lambda rel, size: rel.startswith('skimage/data/') and size > 20000
b = io.BytesIO()
with zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for base in (sp, '/app'):
        for d, _, fs in os.walk(base):
            for n in fs:
                full = os.path.join(d, n)
                rel = os.path.relpath(full, base)
                if big(rel, os.path.getsize(full)):
                    continue
                if any(s in '/' + rel for s in skip) and not rel.startswith('numpy/testing'):
                    continue
                if n.endswith('.py') and not rel.startswith('cv2/'):
                    out = '/tmp/c.pyc'
                    import py_compile
                    try:
                        py_compile.compile(full, out, dfile=rel, doraise=True, invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH, optimize=1)
                    except py_compile.PyCompileError:
                        continue
                    z.write(out, rel + 'c')
                elif n.endswith('.so') or '.so.' in n:
                    if os.path.realpath(full) in used or '.libs' in rel or rel.startswith('cv2/'):
                        z.write(full, rel)
                elif not n.endswith(('.pyc', '.pxd', '.pyx', '.h', '.c', '.a', '.f', '.f90', '.md', '.rst', '.txt')):
                    z.write(full, rel)
print(len(used))
b.getvalue()
`)
const out = zip.toJs()
fs.writeFileSync(E + 'site.zip', out)
for (const f of fs.readdirSync(E + 'py')) if (f.endsWith('.whl')) fs.unlinkSync(E + 'py/' + f)
fs.unlinkSync(E + 'app.zip')
fs.writeFileSync(E + 'py/pyodide-lock.json', JSON.stringify({ ...JSON.parse(fs.readFileSync(E + 'py/pyodide-lock.json')), packages: {} }))
console.log('site.zip', (out.length / 1e6).toFixed(1), 'MB')
process.exit(0)

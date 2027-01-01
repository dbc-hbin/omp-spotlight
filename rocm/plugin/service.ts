import { execFile } from 'node:child_process';
import { existsSync, readFileSync, realpathSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { promisify } from 'node:util';

const origin = 'http://127.0.0.1:8791';
export const endpoint = `${origin}/v1/spotlight`;
export const root = dirname(realpathSync(import.meta.dir));
function selectBackend() {
    const requested = process.env.OMP_SPOTLIGHT_BACKEND;
    if (requested !== undefined) {
        if (requested !== 'rocm' && requested !== 'cuda') throw new TypeError('OMP_SPOTLIGHT_BACKEND must be rocm or cuda');
        return requested;
    }
    const system = process.env.SystemRoot;
    const hip = join(root, '.venv', 'Lib', 'site-packages', '_rocm_sdk_core', 'bin', 'amdhip64_7.dll');
    return system && !existsSync(hip) && existsSync(join(system, 'System32', 'nvcuda.dll')) ? 'cuda' : 'rocm';
}

export const backend = selectBackend();
export const deviceLabel = backend === 'cuda' ? 'NVIDIA CUDA' : 'AMD ROCm';
export const defaultModel = `${backend}-sunbeam-medium-4bit`;
export const levels = ['low', 'medium', 'high'];
export const models = levels.map(level => `${backend}-sunbeam-${level}-4bit`);
export const localKey = new RegExp(`^local-${backend}-[A-Za-z0-9_-]{43}$`);

export type Config = { readonly model: string; readonly preferred: string };

export function serviceKey() {
    const dir = process.env.LOCALAPPDATA;
    if (!dir) throw new TypeError('LOCALAPPDATA is not set');
    const key = readFileSync(join(dir, `omp-spotlight-${backend}`, '8791.key'), 'ascii').trim();
    if (!localKey.test(key)) throw new TypeError('Invalid local Spotlight service key');
    return key;
}

export async function scoreRecall(body: string): Promise<string> {
    // Only an active local session may send recovered lines, never a cloud or preferred route.
    const key = process.env.STENCIL_API_KEY;
    if (!key || !localKey.test(key) || key !== serviceKey()) throw new Error('Local Spotlight is not active');
    const response = await fetch(`${endpoint}/recall`, {
        method: 'POST', body, redirect: 'error', signal: AbortSignal.timeout(5000),
        headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
    });
    if (!response.ok) {
        await response.body?.cancel();
        throw new Error(`Local recall returned HTTP ${response.status}`);
    }
    return response.text();
}

export async function state(key?: string) {
    // Bun fetch honors HTTP_PROXY even for loopback. Exclude the local service for OMP's client too.
    const bypass = process.env.NO_PROXY ?? process.env.no_proxy ?? '';
    if (!bypass.split(',').includes('127.0.0.1')) process.env.NO_PROXY = [bypass, '127.0.0.1'].filter(Boolean).join(',');
    let response: Response;
    try {
        response = await fetch(endpoint, {
            headers: key ? { 'X-Local-Spotlight': 'warm', Authorization: `Bearer ${key}` } : {},
            // Windows can take just over two seconds to report a refused loopback connection.
            signal: AbortSignal.timeout(key ? 15000 : 4000), redirect: 'error',
        });
    } catch (error) {
        if (error instanceof Error && 'code' in error &&
            (error.code === 'ConnectionRefused' || error.code === 'ECONNREFUSED')) return undefined;
        throw error;
    }
    await response.body?.cancel();
    const model = response.headers.get('x-model');
    if (!model || !models.includes(model)) throw new TypeError(`Port 8791 is not serving ${deviceLabel}. Stop the other server before switching backends.`);
    if (response.status !== 204 && response.status !== 503) throw new TypeError(`Unexpected Spotlight response: ${response.status}`);
    return { ready: response.status === 204, model, servedBy: response.headers.get('x-served-by'),
        preferred: decodeURIComponent(response.headers.get('x-preferred') ?? '') };
}

export async function control(key: string, config?: Config) {
    const response = await fetch(`${origin}/${config ? 'configure' : 'shutdown'}`, {
        method: 'POST', headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
        body: JSON.stringify(config ?? {}), signal: AbortSignal.timeout(config ? 65000 : 5000), redirect: 'error',
    });
    if (response.status !== 204) {
        const data: unknown = await response.json();
        throw new TypeError(data && typeof data === 'object' && 'message' in data && typeof data.message === 'string'
            ? data.message : `Spotlight control failed: ${response.status}`);
    }
}

export async function ensure() {
    const current = await state();
    if (current?.ready) return current;
    if (!current) {
        // A native Windows process must outlive the launching SSH/terminal job.
        if (!process.env.SystemRoot) throw new TypeError('SystemRoot is not set');
        const shell = join(process.env.SystemRoot, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe');
        await promisify(execFile)(shell, ['-NoProfile', '-NonInteractive', '-Command',
            `$ErrorActionPreference='Stop'; $r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CurrentDirectory=$PWD.Path;CommandLine=([string][char]34+(Join-Path $PWD.Path '.venv\\Scripts\\pythonw.exe')+[char]34+' -B server.py --log --backend ${backend}')}; exit $r.ReturnValue`],
            { cwd: root, windowsHide: true, timeout: 15000 });
    }
    const end = Date.now() + 60000;
    while (Date.now() < end) {
        await Bun.sleep(250);
        const server = await state();
        if (server?.ready) return server;
    }
    throw new RangeError('Spotlight startup timed out. Check ' + join(root, 'server.log'));
}

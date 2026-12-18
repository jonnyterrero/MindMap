// Dev-only ESM resolver hook for `node --test`.
//
// Node's native TS type-stripping runs our .ts engines directly, but its ESM
// resolver requires explicit file extensions. The lib engines use TypeScript's
// extensionless relative imports (e.g. `import "./insights-engine"`), so this
// hook appends `.ts`/`.tsx`/`.js` when a bare relative specifier resolves to a
// local source file. Also maps the Next `@/` alias to the frontend root.
// Used only for tests — never in the Next.js build.
import { existsSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, resolve as resolvePath } from "node:path";

const EXTS = [".ts", ".tsx", ".js", ".mjs"];
const FRONTEND_ROOT = resolvePath(dirname(fileURLToPath(import.meta.url)), "..");

function resolveWithExt(basePath) {
  for (const ext of EXTS) {
    const candidate = basePath.endsWith(ext) ? basePath : basePath + ext;
    if (existsSync(candidate)) {
      return pathToFileURL(candidate).href;
    }
  }
  // Directory index
  for (const ext of EXTS) {
    const index = resolvePath(basePath, "index" + ext);
    if (existsSync(index)) {
      return pathToFileURL(index).href;
    }
  }
  return null;
}

export async function resolve(specifier, context, next) {
  if (specifier.startsWith("@/")) {
    const mapped = resolvePath(FRONTEND_ROOT, specifier.slice(2));
    const href = resolveWithExt(mapped);
    if (href) return next(href, context);
  }

  const isRelative = specifier.startsWith("./") || specifier.startsWith("../");
  const hasExt = EXTS.some((e) => specifier.endsWith(e));
  if (isRelative && !hasExt && context.parentURL) {
    const parentDir = dirname(fileURLToPath(context.parentURL));
    const href = resolveWithExt(resolvePath(parentDir, specifier));
    if (href) return next(href, context);
  }
  return next(specifier, context);
}

import nextVitals from "eslint-config-next/core-web-vitals";
import nextTs from "eslint-config-next/typescript";

/**
 * Next 16 removed `next lint`. This flat config restores `pnpm lint` via the
 * ESLint CLI. A few React Compiler / hooks rules are errors in the shipped
 * eslint-config-next and fail on pre-existing patterns (setState-in-effect,
 * Date.now during render). Keep them as warnings so lint is a usable gate
 * without a full hooks rewrite in this PR; typecheck + tests remain hard gates.
 */
/** @type {import("eslint").Linter.Config[]} */
const eslintConfig = [
  ...nextVitals,
  ...nextTs,
  {
    ignores: [
      "node_modules/**",
      ".next/**",
      "out/**",
      "build/**",
      "next-env.d.ts",
      "capacitor.config.ts",
      "scripts/**",
    ],
  },
  {
    rules: {
      "react-hooks/set-state-in-effect": "warn",
      "react-hooks/purity": "warn",
      "react/no-unescaped-entities": "warn",
      "@typescript-eslint/no-unused-vars": [
        "warn",
        { argsIgnorePattern: "^_", varsIgnorePattern: "^_" },
      ],
    },
  },
];

export default eslintConfig;

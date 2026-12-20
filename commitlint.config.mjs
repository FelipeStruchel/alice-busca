// Padrão de commit: Conventional Commits (veja CONTRIBUTING.md).
// Exemplo: feat(memoria): busca por significado
export default {
  extends: ['@commitlint/config-conventional'],
  // Merge commits ficam fora do lint (o histórico mantém "Merge: ..." descritivo).
  ignores: [(msg) => /^Merge\b/.test(msg)],
};

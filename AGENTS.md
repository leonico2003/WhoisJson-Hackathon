# Instrucciones para Codex (plantilla para integrar)

No reemplazar instrucciones existentes. Las reglas oficiales del reto y el código verificado prevalecen sobre estos documentos. Leer `docs/research/PROJECT_CONTEXT.md`, `LITERATURE_REVIEW.md`, `ANDESNET_ARCHITECTURE.md`, `MATHEMATICAL_FORMULATION.md` y `docs/EXPERIMENTAL_PLAN.md`, `DECISION_LOG.md` antes de diseñar modelos.

- Auditar repositorio, métrica, datos, coordenadas, unidades y formato de submission antes de implementar.
- Priorizar la métrica oficial, reproducibilidad y generalización; no asumir que AndesNet es superior.
- Implementar incrementalmente en PyTorch si es compatible con el entorno existente. Reutilizar infraestructura oficial.
- Separar datos por grupos temporales antes de normalizar; ajustar estadísticas solo con entrenamiento. No usar test para selección.
- Mantener configuraciones, semillas, versiones, checkpoints y resultados por experimento. No subir datos, credenciales ni pesos pesados a Git.
- Ejecutar pruebas de dimensiones, remapeo, pérdidas y submission. Registrar fallos y decisiones en DECISION_LOG.md.
- No inventar resultados ni afirmar novedad científica. Solicitar confirmación ante cambios incompatibles con reglas oficiales.

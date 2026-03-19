"""
Fooocus Extension Manager
=========================
Sistema de extensiones inspirado en Stable Diffusion WebUI.

Las extensiones se colocan en la carpeta `extensions/` del directorio raíz de Fooocus.
Cada extensión es una carpeta que contiene un archivo `extension.py` con una clase
que hereda de `BaseExtension`.

Estructura de una extensión:
    extensions/
        mi_extension/
            extension.py       # Código principal (obligatorio)
            requirements.txt   # Dependencias opcionales
            README.md          # Documentación opcional

Ejemplo mínimo de extension.py:
    from modules.extension_manager import BaseExtension

    class Extension(BaseExtension):
        name = "Mi Extensión"
        version = "1.0.0"
        description = "Hace algo útil"

        def on_generate_before(self, async_task, **kwargs):
            # Modificar parámetros antes de generar
            pass

        def on_generate_after(self, imgs, async_task, **kwargs):
            # Procesar imágenes después de generar
            return imgs
"""

import os
import sys
import importlib.util
import traceback
from typing import List, Optional, Any


EXTENSIONS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'extensions'))

# Registro global de extensiones cargadas
_loaded_extensions: List['BaseExtension'] = []
_extensions_initialized = False


class BaseExtension:
    """
    Clase base para todas las extensiones de Fooocus.

    Para crear una extensión, hereda de esta clase y sobreescribe
    los métodos que necesites.

    Atributos de clase a definir en tu extensión:
        name (str): Nombre de la extensión.
        version (str): Versión (ej: "1.0.0").
        description (str): Descripción breve.
        author (str): Autor (opcional).
        enabled (bool): Si la extensión está activa por defecto.
    """

    name: str = "Extensión sin nombre"
    version: str = "0.0.1"
    description: str = ""
    author: str = ""
    enabled: bool = True

    def __init__(self):
        pass

    # ------------------------------------------------------------------
    # Hooks de ciclo de vida del modelo
    # ------------------------------------------------------------------

    def on_model_before_load(self, model_name: str, **kwargs) -> str:
        """
        Llamado justo antes de cargar un modelo.

        Args:
            model_name: Nombre del archivo del modelo a cargar.

        Returns:
            El nombre del modelo (puede ser modificado).
        """
        return model_name

    def on_model_after_load(self, model, model_name: str, model_type: str, **kwargs):
        """
        Llamado después de cargar un modelo.

        Args:
            model: El objeto StableDiffusionModel cargado.
            model_name: Nombre del archivo del modelo.
            model_type: Tipo detectado ('sdxl', 'sd15', 'sdxl_refiner', etc).
        """
        pass

    # ------------------------------------------------------------------
    # Hooks de generación de imágenes
    # ------------------------------------------------------------------

    def on_generate_before(self, async_task, **kwargs):
        """
        Llamado antes de iniciar la generación de imágenes.
        Puede modificar parámetros de async_task directamente.

        Args:
            async_task: El objeto AsyncTask con todos los parámetros.
        """
        pass

    def on_generate_after(self, imgs: list, async_task, **kwargs) -> list:
        """
        Llamado después de generar imágenes (antes de guardarlas).

        Args:
            imgs: Lista de imágenes generadas (numpy arrays).
            async_task: El objeto AsyncTask.

        Returns:
            Lista de imágenes (puede ser modificada/filtrada).
        """
        return imgs

    # ------------------------------------------------------------------
    # Hooks de prompt
    # ------------------------------------------------------------------

    def on_prompt(self, positive: str, negative: str, async_task, **kwargs):
        """
        Llamado antes de codificar los prompts.
        Permite modificar los prompts positivo y negativo.

        Args:
            positive: Texto del prompt positivo.
            negative: Texto del prompt negativo.
            async_task: El objeto AsyncTask.

        Returns:
            Tupla (positive, negative) modificados.
        """
        return positive, negative

    # ------------------------------------------------------------------
    # Hooks de UI (Gradio)
    # ------------------------------------------------------------------

    def on_ui_tabs(self):
        """
        Llamado al construir la interfaz de usuario.
        Devuelve una lista de tuplas (gradio_component, tab_name, elem_id)
        para agregar pestañas adicionales a la UI.

        Returns:
            Lista de (gr.Blocks, str, str) o None.
        """
        return None

    def on_ui_settings(self):
        """
        Llamado al construir la sección de configuración.
        Permite agregar opciones propias a la UI.
        """
        pass

    # ------------------------------------------------------------------
    # Hooks de pipeline
    # ------------------------------------------------------------------

    def on_pipeline_before_sample(self, positive_cond, negative_cond, **kwargs):
        """
        Llamado antes del paso de muestreo (diffusion sampling).

        Returns:
            Tupla (positive_cond, negative_cond) opcionalmente modificados.
        """
        return positive_cond, negative_cond

    def on_pipeline_after_sample(self, imgs: list, **kwargs) -> list:
        """
        Llamado después del paso de muestreo, antes del VAE decode.

        Returns:
            Lista de tensores latentes (puede ser modificada).
        """
        return imgs

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------

    def log(self, message: str):
        """Imprime un mensaje con el prefijo de la extensión."""
        print(f'[Extension:{self.name}] {message}')

    @property
    def extension_dir(self) -> str:
        """Directorio raíz de esta extensión."""
        return os.path.join(EXTENSIONS_DIR, self.__class__.__module__.split('.')[-2])


# ------------------------------------------------------------------
# Funciones del gestor
# ------------------------------------------------------------------

def _install_requirements(extension_dir: str):
    """Instala dependencias de una extensión si existe requirements.txt."""
    req_file = os.path.join(extension_dir, 'requirements.txt')
    if os.path.exists(req_file):
        import subprocess
        print(f'[ExtensionManager] Installing requirements for {os.path.basename(extension_dir)}...')
        try:
            subprocess.check_call([
                sys.executable, '-m', 'pip', 'install',
                '-r', req_file, '--quiet', '--break-system-packages'
            ])
        except Exception as e:
            print(f'[ExtensionManager] Warning: could not install requirements: {e}')


def load_extensions():
    """
    Descubre y carga todas las extensiones desde la carpeta `extensions/`.
    Se llama automáticamente al iniciar Fooocus.
    """
    global _loaded_extensions, _extensions_initialized

    if _extensions_initialized:
        return _loaded_extensions

    _extensions_initialized = True

    if not os.path.exists(EXTENSIONS_DIR):
        os.makedirs(EXTENSIONS_DIR, exist_ok=True)
        print(f'[ExtensionManager] Created extensions directory: {EXTENSIONS_DIR}')
        _write_readme()
        return _loaded_extensions

    print(f'[ExtensionManager] Loading extensions from: {EXTENSIONS_DIR}')

    for entry in sorted(os.listdir(EXTENSIONS_DIR)):
        ext_dir = os.path.join(EXTENSIONS_DIR, entry)
        if not os.path.isdir(ext_dir):
            continue

        ext_file = os.path.join(ext_dir, 'extension.py')
        if not os.path.exists(ext_file):
            continue

        # Comprobar si está deshabilitada (archivo .disabled)
        if os.path.exists(os.path.join(ext_dir, '.disabled')):
            print(f'[ExtensionManager] Skipping disabled extension: {entry}')
            continue

        try:
            _install_requirements(ext_dir)

            spec = importlib.util.spec_from_file_location(
                f'extensions.{entry}.extension', ext_file
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)

            if not hasattr(module, 'Extension'):
                print(f'[ExtensionManager] Warning: {entry}/extension.py has no "Extension" class.')
                continue

            ext_class = module.Extension
            if not issubclass(ext_class, BaseExtension):
                print(f'[ExtensionManager] Warning: Extension class in {entry} must inherit BaseExtension.')
                continue

            instance = ext_class()
            if not instance.enabled:
                print(f'[ExtensionManager] Skipping disabled extension: {instance.name}')
                continue

            _loaded_extensions.append(instance)
            print(f'[ExtensionManager] Loaded: {instance.name} v{instance.version} ({entry})')

        except Exception:
            print(f'[ExtensionManager] ERROR loading extension "{entry}":')
            traceback.print_exc()

    print(f'[ExtensionManager] {len(_loaded_extensions)} extension(s) loaded.')
    return _loaded_extensions


def get_extensions() -> List[BaseExtension]:
    """Devuelve la lista de extensiones activas cargadas."""
    if not _extensions_initialized:
        load_extensions()
    return _loaded_extensions


# ------------------------------------------------------------------
# Funciones de dispatch de hooks
# ------------------------------------------------------------------

def call_model_before_load(model_name: str) -> str:
    for ext in get_extensions():
        try:
            model_name = ext.on_model_before_load(model_name)
        except Exception:
            print(f'[ExtensionManager] Error in {ext.name}.on_model_before_load:')
            traceback.print_exc()
    return model_name


def call_model_after_load(model, model_name: str, model_type: str):
    for ext in get_extensions():
        try:
            ext.on_model_after_load(model, model_name, model_type)
        except Exception:
            print(f'[ExtensionManager] Error in {ext.name}.on_model_after_load:')
            traceback.print_exc()


def call_generate_before(async_task):
    for ext in get_extensions():
        try:
            ext.on_generate_before(async_task)
        except Exception:
            print(f'[ExtensionManager] Error in {ext.name}.on_generate_before:')
            traceback.print_exc()


def call_generate_after(imgs: list, async_task) -> list:
    for ext in get_extensions():
        try:
            imgs = ext.on_generate_after(imgs, async_task)
        except Exception:
            print(f'[ExtensionManager] Error in {ext.name}.on_generate_after:')
            traceback.print_exc()
    return imgs


def call_prompt(positive: str, negative: str, async_task):
    for ext in get_extensions():
        try:
            positive, negative = ext.on_prompt(positive, negative, async_task)
        except Exception:
            print(f'[ExtensionManager] Error in {ext.name}.on_prompt:')
            traceback.print_exc()
    return positive, negative


def call_pipeline_before_sample(positive_cond, negative_cond):
    for ext in get_extensions():
        try:
            positive_cond, negative_cond = ext.on_pipeline_before_sample(positive_cond, negative_cond)
        except Exception:
            print(f'[ExtensionManager] Error in {ext.name}.on_pipeline_before_sample:')
            traceback.print_exc()
    return positive_cond, negative_cond


def call_ui_tabs():
    """Recopila pestañas adicionales de todas las extensiones."""
    tabs = []
    for ext in get_extensions():
        try:
            result = ext.on_ui_tabs()
            if result:
                tabs.extend(result)
        except Exception:
            print(f'[ExtensionManager] Error in {ext.name}.on_ui_tabs:')
            traceback.print_exc()
    return tabs


# ------------------------------------------------------------------
# Helper interno
# ------------------------------------------------------------------

def _write_readme():
    readme = os.path.join(EXTENSIONS_DIR, 'README.md')
    if os.path.exists(readme):
        return
    content = """# Extensiones de Fooocus

Coloca aquí tus extensiones. Cada extensión es una carpeta que contiene `extension.py`.

## Estructura

```
extensions/
    mi_extension/
        extension.py        # Requerido
        requirements.txt    # Opcional - dependencias pip
        README.md           # Opcional
        .disabled           # Si existe, la extensión se omite
```

## Plantilla de extension.py

```python
from modules.extension_manager import BaseExtension

class Extension(BaseExtension):
    name = "Mi Extensión"
    version = "1.0.0"
    description = "Descripción de lo que hace"
    author = "Tu nombre"

    def on_generate_before(self, async_task, **kwargs):
        # Modifica parámetros antes de generar
        # async_task.prompt += ", masterpiece"
        pass

    def on_generate_after(self, imgs, async_task, **kwargs):
        # Procesa imágenes después de generar
        return imgs

    def on_prompt(self, positive, negative, async_task, **kwargs):
        # Modifica los prompts
        return positive, negative
```

## Hooks disponibles

| Método | Cuándo se llama |
|--------|----------------|
| `on_model_before_load(model_name)` | Antes de cargar un modelo |
| `on_model_after_load(model, name, type)` | Después de cargar un modelo |
| `on_generate_before(async_task)` | Antes de iniciar la generación |
| `on_generate_after(imgs, async_task)` | Después de generar imágenes |
| `on_prompt(positive, negative, async_task)` | Antes de codificar prompts |
| `on_pipeline_before_sample(pos_cond, neg_cond)` | Antes del muestreo de difusión |
| `on_ui_tabs()` | Al construir la UI de Gradio |
"""
    with open(readme, 'w', encoding='utf-8') as f:
        f.write(content)

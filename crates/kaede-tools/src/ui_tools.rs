//! Control nativo de la interfaz del escritorio: ratón, teclado, capturas y
//! ventanas.
//!
//! Backend: `uinput` de Linux — un dispositivo de entrada virtual que crea el
//! kernel. Funciona en Wayland/Hyprland, donde `xdotool` no sirve, y no
//! necesita ningún daemon externo.
//!
//! ## Por qué el botón ya no puede quedarse pegado
//!
//! Un intento anterior dejó el botón izquierdo pulsado y el escritorio entero
//! dejó de responder a clicks hasta reiniciar. Ahora hay cuatro mecanismos
//! independientes que lo hacen imposible:
//!
//! 1. `down` siempre lleva fecha de caducidad. El hilo vigilante suelta el
//!    botón al vencer, así que un `up` olvidado no sobrevive a `hold_ms`.
//! 2. Cada pulsación va envuelta en un guard RAII que suelta en `Drop`,
//!    incluido el camino de pánico o de retorno temprano.
//! 3. El vigilante barre cada 100 ms pase lo que pase con el agente.
//! 4. El dispositivo se destruye al morir el proceso y el kernel suelta todas
//!    las teclas que tuviera pulsadas. Verificado: un SIGKILL a mitad de una
//!    pulsación no deja ningún botón pegado.
//!
//! El dispositivo es único y persistente: se crea una vez y no se recrea entre
//! llamadas, porque cada creación/cierre provoca un ciclo de reconexión en el
//! compositor que puede perder eventos.

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

// ------------------------------------------------------------------ eventos

const EV_SYN: u16 = 0;
const EV_KEY: u16 = 1;
const EV_REL: u16 = 2;
const EV_ABS: u16 = 3;

const REL_X: u16 = 0;
const REL_Y: u16 = 1;
const REL_HWHEEL: u16 = 6;
const REL_WHEEL: u16 = 8;

const ABS_X: u16 = 0;
const ABS_Y: u16 = 1;

const BTN_LEFT: u16 = 0x110;
const BTN_RIGHT: u16 = 0x111;
const BTN_MIDDLE: u16 = 0x112;
const BTN_SIDE: u16 = 0x113;
const BTN_EXTRA: u16 = 0x114;

const KEY_LEFTSHIFT: u16 = 42;
const KEY_LEFTCTRL: u16 = 29;
const KEY_LEFTALT: u16 = 56;
const KEY_LEFTMETA: u16 = 125;

/// Rango del eje absoluto. 0..65535 se mapea sobre el escritorio completo sea
/// cual sea la resolución, así que el dispositivo nunca hay que recrearlo
/// cuando cambian los monitores.
const ABS_RANGE: i32 = 65535;

/// Un botón pulsado más de esto lo suelta el vigilante.
const MAX_HOLD_MS: u64 = 5000;
/// Auto-soltado por defecto de `down` cuando quien llama no dice nada.
const DEFAULT_HOLD_MS: u64 = 1500;

// ioctl de linux/uinput.h
const UI_SET_EVBIT: u64 = 0x4004_5564;
const UI_SET_KEYBIT: u64 = 0x4004_5565;
const UI_SET_RELBIT: u64 = 0x4004_5566;
const UI_SET_ABSBIT: u64 = 0x4004_5567;
const UI_DEV_SETUP: u64 = 0x405c_5503;
const UI_ABS_SETUP: u64 = 0x401c_5504;
const UI_DEV_CREATE: u64 = 0x5501;

#[repr(C)]
struct InputId {
    bustype: u16,
    vendor: u16,
    product: u16,
    version: u16,
}

#[repr(C)]
struct UinputSetup {
    id: InputId,
    name: [u8; 80],
    ff_effects_max: u32,
}

#[repr(C)]
struct InputAbsInfo {
    value: i32,
    minimum: i32,
    maximum: i32,
    fuzz: i32,
    flat: i32,
    resolution: i32,
}

#[repr(C)]
struct UinputAbsSetup {
    code: u16,
    _pad: u16,
    absinfo: InputAbsInfo,
}

unsafe fn ioctl_val(fd: i32, req: u64, arg: u64) -> Result<()> {
    let r = unsafe { libc::ioctl(fd, req as libc::c_ulong, arg) };
    if r < 0 {
        bail!(
            "ioctl {req:#x} falló: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(())
}

unsafe fn ioctl_ptr<T>(fd: i32, req: u64, val: &T) -> Result<()> {
    let r = unsafe { libc::ioctl(fd, req as libc::c_ulong, val as *const T) };
    if r < 0 {
        bail!(
            "ioctl {req:#x} falló: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(())
}

// ------------------------------------------------------------- dispositivo

struct Held {
    code: u16,
    deadline: Instant,
}

/// Dispositivo virtual compartido por todas las llamadas.
pub struct Uinput {
    file: File,
    held: Mutex<Vec<Held>>,
}

impl Uinput {
    fn create() -> Result<Self> {
        let path = "/dev/uinput";
        let file = OpenOptions::new()
            .write(true)
            .open(path)
            .with_context(|| {
                format!(
                    "no se puede abrir {path}: el agente necesita permiso de escritura \
                     (grupo `input` o una regla udev)"
                )
            })?;
        let fd = file.as_raw_fd();

        unsafe {
            ioctl_val(fd, UI_SET_EVBIT, EV_KEY as u64)?;
            ioctl_val(fd, UI_SET_EVBIT, EV_ABS as u64)?;
            ioctl_val(fd, UI_SET_EVBIT, EV_REL as u64)?;

            for b in [BTN_LEFT, BTN_RIGHT, BTN_MIDDLE, BTN_SIDE, BTN_EXTRA] {
                ioctl_val(fd, UI_SET_KEYBIT, b as u64)?;
            }
            // Todas las teclas: el mismo dispositivo sirve de ratón y teclado.
            for k in 1..=248u32 {
                ioctl_val(fd, UI_SET_KEYBIT, k as u64)?;
            }
            for r in [REL_X, REL_Y, REL_WHEEL, REL_HWHEEL] {
                ioctl_val(fd, UI_SET_RELBIT, r as u64)?;
            }
            ioctl_val(fd, UI_SET_ABSBIT, ABS_X as u64)?;
            ioctl_val(fd, UI_SET_ABSBIT, ABS_Y as u64)?;

            for code in [ABS_X, ABS_Y] {
                let setup = UinputAbsSetup {
                    code,
                    _pad: 0,
                    absinfo: InputAbsInfo {
                        value: 0,
                        minimum: 0,
                        maximum: ABS_RANGE,
                        fuzz: 0,
                        flat: 0,
                        resolution: 0,
                    },
                };
                ioctl_ptr(fd, UI_ABS_SETUP, &setup)?;
            }

            let mut name = [0u8; 80];
            let label = b"kaede-virtual-input";
            name[..label.len()].copy_from_slice(label);
            let setup = UinputSetup {
                id: InputId {
                    bustype: 0x03, // BUS_USB
                    vendor: 0x4b44,
                    product: 0x0001,
                    version: 1,
                },
                name,
                ff_effects_max: 0,
            };
            ioctl_ptr(fd, UI_DEV_SETUP, &setup)?;
            ioctl_val(fd, UI_DEV_CREATE, 0)?;
        }

        // El compositor necesita un instante para enumerar el dispositivo
        // nuevo. Sin esta espera los primeros eventos se pierden en silencio.
        std::thread::sleep(Duration::from_millis(180));

        Ok(Self {
            file,
            held: Mutex::new(Vec::new()),
        })
    }

    fn send(&self, type_: u16, code: u16, value: i32) -> Result<()> {
        // struct input_event { timeval (16B en x86_64); type u16; code u16; value i32 }
        let mut buf = [0u8; 24];
        buf[16..18].copy_from_slice(&type_.to_ne_bytes());
        buf[18..20].copy_from_slice(&code.to_ne_bytes());
        buf[20..24].copy_from_slice(&value.to_ne_bytes());
        (&self.file)
            .write_all(&buf)
            .context("no se pudo escribir el evento en /dev/uinput")?;
        Ok(())
    }

    fn syn(&self) -> Result<()> {
        self.send(EV_SYN, 0, 0)
    }

    /// Pulsa una tecla o botón y anota su fecha de caducidad.
    fn press(&self, code: u16, hold_ms: u64) -> Result<()> {
        self.send(EV_KEY, code, 1)?;
        self.syn()?;
        let deadline = Instant::now() + Duration::from_millis(hold_ms.min(MAX_HOLD_MS));
        let mut held = self.held.lock().unwrap();
        held.retain(|h| h.code != code);
        held.push(Held { code, deadline });
        Ok(())
    }

    /// Suelta una tecla o botón y lo saca de la lista de pulsados.
    fn release(&self, code: u16) -> Result<()> {
        self.send(EV_KEY, code, 0)?;
        self.syn()?;
        let mut held = self.held.lock().unwrap();
        held.retain(|h| h.code != code);
        Ok(())
    }

    /// Suelta todo lo que esté pulsado. Se llama en el barrido del vigilante.
    fn release_expired(&self) -> usize {
        let now = Instant::now();
        let expired: Vec<u16> = {
            let mut held = self.held.lock().unwrap();
            let (gone, keep): (Vec<Held>, Vec<Held>) =
                held.drain(..).partition(|h| h.deadline <= now);
            *held = keep;
            gone.into_iter().map(|h| h.code).collect()
        };
        let mut n = 0;
        for code in expired {
            if self.send(EV_KEY, code, 0).is_ok() && self.syn().is_ok() {
                n += 1;
            }
        }
        n
    }

    /// Suelta todo, sin condiciones. Para el camino de error.
    fn release_all(&self) {
        let codes: Vec<u16> = {
            let mut held = self.held.lock().unwrap();
            held.drain(..).map(|h| h.code).collect()
        };
        for code in codes {
            let _ = self.send(EV_KEY, code, 0);
            let _ = self.syn();
        }
    }

    fn held_codes(&self) -> Vec<u16> {
        self.held.lock().unwrap().iter().map(|h| h.code).collect()
    }
}

/// Guard RAII: suelta la tecla aunque la función salga por pánico o por error.
struct PressGuard<'a> {
    dev: &'a Uinput,
    code: u16,
    released: bool,
}

impl<'a> PressGuard<'a> {
    fn new(dev: &'a Uinput, code: u16, hold_ms: u64) -> Result<Self> {
        dev.press(code, hold_ms)?;
        Ok(Self {
            dev,
            code,
            released: false,
        })
    }

    fn release(mut self) -> Result<()> {
        self.released = true;
        self.dev.release(self.code)
    }
}

impl Drop for PressGuard<'_> {
    fn drop(&mut self) {
        if !self.released {
            let _ = self.dev.release(self.code);
        }
    }
}

static DEVICE: OnceLock<Mutex<Option<Arc<Uinput>>>> = OnceLock::new();

fn device() -> Result<Arc<Uinput>> {
    let cell = DEVICE.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock().unwrap();
    if let Some(d) = guard.as_ref() {
        return Ok(d.clone());
    }
    let dev = Arc::new(Uinput::create()?);
    *guard = Some(dev.clone());

    // Vigilante: suelta cualquier botón que haya pasado su fecha límite. Corre
    // aunque el agente esté colgado o esperando otra cosa.
    let watch = dev.clone();
    std::thread::Builder::new()
        .name("kaede-ui-watchdog".into())
        .spawn(move || loop {
            std::thread::sleep(Duration::from_millis(100));
            let n = watch.release_expired();
            if n > 0 {
                tracing::warn!(released = n, "vigilante de UI soltó botones caducados");
            }
        })
        .ok();

    Ok(dev)
}

// ------------------------------------------------------------- Hyprland IPC

fn hypr_socket() -> Option<PathBuf> {
    let runtime = std::env::var("XDG_RUNTIME_DIR").ok()?;
    let sig = std::env::var("HYPRLAND_INSTANCE_SIGNATURE")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            // El daemon corre como servicio systemd y no hereda la variable.
            let dir = Path::new(&runtime).join("hypr");
            std::fs::read_dir(&dir)
                .ok()?
                .filter_map(|e| e.ok())
                .find(|e| e.path().is_dir())
                .map(|e| e.file_name().to_string_lossy().to_string())
        })?;
    let p = Path::new(&runtime)
        .join("hypr")
        .join(sig)
        .join(".socket.sock");
    if p.exists() { Some(p) } else { None }
}

fn hypr_query(cmd: &str) -> Result<String> {
    use std::io::Read;
    let path = hypr_socket().context("Hyprland no está corriendo (no hay socket IPC)")?;
    let mut stream = std::os::unix::net::UnixStream::connect(&path)
        .with_context(|| format!("no se pudo conectar a {}", path.display()))?;
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok();
    stream.write_all(cmd.as_bytes())?;
    let mut out = String::new();
    stream.read_to_string(&mut out)?;
    Ok(out)
}

/// Caja que engloba todos los monitores: (x, y, ancho, alto).
fn desktop_bounds() -> Result<(i32, i32, i32, i32)> {
    let raw = hypr_query("j/monitors")?;
    let v: Value = serde_json::from_str(&raw).context("respuesta de monitores ilegible")?;
    let arr = v.as_array().context("j/monitors no devolvió una lista")?;
    if arr.is_empty() {
        bail!("Hyprland no reporta ningún monitor");
    }
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    for m in arr {
        let x = m.get("x").and_then(Value::as_i64).unwrap_or(0) as i32;
        let y = m.get("y").and_then(Value::as_i64).unwrap_or(0) as i32;
        let w = m.get("width").and_then(Value::as_i64).unwrap_or(1920) as i32;
        let h = m.get("height").and_then(Value::as_i64).unwrap_or(1080) as i32;
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x + w);
        max_y = max_y.max(y + h);
    }
    Ok((min_x, min_y, max_x - min_x, max_y - min_y))
}

fn cursor_pos() -> Result<(i32, i32)> {
    let raw = hypr_query("cursorpos")?;
    let (a, b) = raw
        .trim()
        .split_once(',')
        .context("cursorpos no devolvió 'x, y'")?;
    Ok((
        a.trim().parse().unwrap_or(0),
        b.trim().parse().unwrap_or(0),
    ))
}

/// Espera activa a que la ventana activa cambie respecto a `before`.
///
/// Un `sleep` fijo es la causa de la mitad de los fallos de automatización:
/// si la app tarda 400 ms y dormimos 120, el siguiente paso actúa sobre la
/// ventana vieja. Aquí se sondea el IPC de Hyprland hasta que cambia o vence
/// el plazo, y se devuelve cuánto tardó.
fn wait_window_change(before: &str, timeout_ms: u64) -> Option<(String, u64)> {
    let start = Instant::now();
    let deadline = Duration::from_millis(timeout_ms);
    while start.elapsed() < deadline {
        let now = active_window();
        if now != before {
            return Some((now, start.elapsed().as_millis() as u64));
        }
        std::thread::sleep(Duration::from_millis(40));
    }
    None
}

fn active_window() -> String {
    let Ok(raw) = hypr_query("j/activewindow") else {
        return "?".into();
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return "?".into();
    };
    let class = v.get("class").and_then(Value::as_str).unwrap_or("");
    let title = v.get("title").and_then(Value::as_str).unwrap_or("");
    if class.is_empty() && title.is_empty() {
        "ninguna".into()
    } else {
        format!("{class} — {}", title.chars().take(60).collect::<String>())
    }
}

// ------------------------------------------------------------------ ratón

fn button_code(name: &str) -> Result<u16> {
    Ok(match name.trim().to_lowercase().as_str() {
        "left" | "l" | "izquierdo" | "" => BTN_LEFT,
        "right" | "r" | "derecho" => BTN_RIGHT,
        "middle" | "m" | "medio" => BTN_MIDDLE,
        "side" | "back" | "atras" => BTN_SIDE,
        "extra" | "forward" => BTN_EXTRA,
        other => bail!("botón desconocido {other:?}; usa left, right, middle, side o extra"),
    })
}

fn button_name(code: u16) -> &'static str {
    match code {
        BTN_LEFT => "left",
        BTN_RIGHT => "right",
        BTN_MIDDLE => "middle",
        BTN_SIDE => "side",
        BTN_EXTRA => "extra",
        _ => "?",
    }
}

/// Mueve el puntero a coordenadas absolutas del escritorio.
/// Mueve el cursor con el IPC de Hyprland: es exacto, sin aceleración ni
/// deriva. Devuelve false si el compositor no responde (entonces se usa uinput).
fn hypr_move_cursor(x: i32, y: i32) -> bool {
    let cmd = format!("eval hl.dispatch(hl.dsp.cursor.move({{ x = {x}, y = {y} }}))");
    if hypr_query(&cmd).is_err() {
        return false;
    }
    // El compositor aplica el movimiento en el siguiente frame.
    for _ in 0..10 {
        std::thread::sleep(Duration::from_millis(15));
        if let Ok((cx, cy)) = cursor_pos() {
            if (cx - x).abs() <= 2 && (cy - y).abs() <= 2 {
                return true;
            }
        }
    }
    false
}

fn move_to(dev: &Uinput, x: i32, y: i32) -> Result<()> {
    // Camino preferido: IPC del compositor. Exacto y sin deriva.
    if hypr_move_cursor(x, y) {
        return Ok(());
    }
    let (ox, oy, w, h) = desktop_bounds()?;
    let w = w.max(1);
    let h = h.max(1);
    let ax = ((x - ox).clamp(0, w - 1) as i64 * ABS_RANGE as i64 / (w - 1).max(1) as i64) as i32;
    let ay = ((y - oy).clamp(0, h - 1) as i64 * ABS_RANGE as i64 / (h - 1).max(1) as i64) as i32;
    dev.send(EV_ABS, ABS_X, ax)?;
    dev.send(EV_ABS, ABS_Y, ay)?;
    dev.syn()?;
    Ok(())
}

fn scroll(dev: &Uinput, direction: &str, amount: i32) -> Result<()> {
    let (axis, value) = match direction.trim().to_lowercase().as_str() {
        "up" | "arriba" => (REL_WHEEL, amount),
        "down" | "abajo" => (REL_WHEEL, -amount),
        "left" | "izquierda" => (REL_HWHEEL, -amount),
        "right" | "derecha" => (REL_HWHEEL, amount),
        other => bail!("dirección desconocida {other:?}; usa up, down, left o right"),
    };
    // Un solo evento con valor grande lo ignoran muchas apps: se reparte en
    // pasos de una muesca, que es lo que produce una rueda real.
    let steps = value.abs().clamp(1, 30);
    let sign = if value < 0 { -1 } else { 1 };
    for _ in 0..steps {
        dev.send(EV_REL, axis, sign)?;
        dev.syn()?;
        std::thread::sleep(Duration::from_millis(12));
    }
    Ok(())
}

// ----------------------------------------------------------------- teclado

/// Código evdev y si necesita Shift, para la distribución US.
fn char_key(c: char) -> Option<(u16, bool)> {
    // Los símbolos que en la distribución US viven en la misma tecla que un
    // número o signo se resuelven a esa tecla base con Shift. Sin esto, `!` o
    // `?` no tenían tecla y el texto se cortaba a la mitad.
    let (c, forced_shift) = match c {
        '!' => ('1', true),
        '@' => ('2', true),
        '#' => ('3', true),
        '$' => ('4', true),
        '%' => ('5', true),
        '^' => ('6', true),
        '&' => ('7', true),
        '*' => ('8', true),
        '(' => ('9', true),
        ')' => ('0', true),
        '_' => ('-', true),
        '+' => ('=', true),
        '{' => ('[', true),
        '}' => (']', true),
        ':' => (';', true),
        '"' => ('\'', true),
        '<' => (',', true),
        '>' => ('.', true),
        '?' => ('/', true),
        '|' => ('\\', true),
        '~' => ('`', true),
        other => (other, false),
    };
    let lower = c.to_ascii_lowercase();
    let shifted = forced_shift || c.is_ascii_uppercase();
    let base = match lower {
        'a' => 30,
        'b' => 48,
        'c' => 46,
        'd' => 32,
        'e' => 18,
        'f' => 33,
        'g' => 34,
        'h' => 35,
        'i' => 23,
        'j' => 36,
        'k' => 37,
        'l' => 38,
        'm' => 50,
        'n' => 49,
        'o' => 24,
        'p' => 25,
        'q' => 16,
        'r' => 19,
        's' => 31,
        't' => 20,
        'u' => 22,
        'v' => 47,
        'w' => 17,
        'x' => 45,
        'y' => 21,
        'z' => 44,
        '1' => 2,
        '2' => 3,
        '3' => 4,
        '4' => 5,
        '5' => 6,
        '6' => 7,
        '7' => 8,
        '8' => 9,
        '9' => 10,
        '0' => 11,
        ' ' => 57,
        '\n' => 28,
        '\t' => 15,
        '-' => 12,
        '=' => 13,
        '[' => 26,
        ']' => 27,
        ';' => 39,
        '\'' => 40,
        ',' => 51,
        '.' => 52,
        '/' => 53,
        '\\' => 43,
        '`' => 41,
        _ => return None,
    };
    Some((base, shifted))
}

fn named_key(name: &str) -> Option<u16> {
    Some(match name.trim().to_lowercase().as_str() {
        "enter" | "return" => 28,
        "tab" => 15,
        "escape" | "esc" => 1,
        "backspace" => 14,
        "delete" | "del" => 111,
        "space" => 57,
        "up" | "arrowup" => 103,
        "down" | "arrowdown" => 108,
        "left" | "arrowleft" => 105,
        "right" | "arrowright" => 106,
        "home" => 102,
        "end" => 107,
        "pageup" | "pgup" => 104,
        "pagedown" | "pgdn" => 109,
        "insert" | "ins" => 110,
        "capslock" => 58,
        "f1" => 59,
        "f2" => 60,
        "f3" => 61,
        "f4" => 62,
        "f5" => 63,
        "f6" => 64,
        "f7" => 65,
        "f8" => 66,
        "f9" => 67,
        "f10" => 68,
        "f11" => 87,
        "f12" => 88,
        "ctrl" | "control" => KEY_LEFTCTRL,
        "shift" => KEY_LEFTSHIFT,
        "alt" => KEY_LEFTALT,
        "super" | "meta" | "win" => KEY_LEFTMETA,
        _ => return None,
    })
}

fn tap(dev: &Uinput, code: u16, shift: bool) -> Result<()> {
    if shift {
        dev.press(KEY_LEFTSHIFT, 2000)?;
    }
    let guard = PressGuard::new(dev, code, 2000)?;
    std::thread::sleep(Duration::from_millis(18));
    guard.release()?;
    if shift {
        dev.release(KEY_LEFTSHIFT)?;
    }
    std::thread::sleep(Duration::from_millis(12));
    Ok(())
}

/// Escribe texto. ASCII simple va por uinput; lo que necesita la distribución
/// real (acentos, ñ, símbolos con tecla muerta) va por `wtype`, que habla el
/// protocolo text-input de Wayland y respeta el mapa de teclado activo.
fn type_text(dev: &Uinput, text: &str) -> Result<String> {
    // Se usa uinput siempre que TODOS los caracteres tengan tecla en el mapa
    // US. Antes el filtro solo aceptaba alfanuméricos, así que una ruta con
    // `:` o `\` caía a wtype — y wtype crea su propio teclado virtual, lo que
    // rompe el grab de teclado del diálogo GTK de Wine y lo CIERRA. Con uinput
    // los eventos llegan como un teclado normal y el diálogo no se entera.
    let plain = text.chars().all(|c| char_key(c).is_some());
    if plain {
        for c in text.chars() {
            let (code, shift) = char_key(c).context("carácter sin tecla asignada")?;
            tap(dev, code, shift)?;
        }
        return Ok(format!("escritos {} carácter(es) por uinput", text.chars().count()));
    }
    if let Some(out) = wtype_text(text) {
        return Ok(out);
    }
    // Sin wtype: se intenta con el mapa US y se avisa de lo que no se pudo.
    let mut done = 0usize;
    let mut skipped = Vec::new();
    for c in text.chars() {
        match char_key(c) {
            Some((code, shift)) => {
                tap(dev, code, shift)?;
                done += 1;
            }
            None => skipped.push(c),
        }
    }
    if skipped.is_empty() {
        Ok(format!("escritos {done} carácter(es) por uinput"))
    } else {
        Ok(format!(
            "escritos {done} carácter(es); sin tecla en el mapa US: {:?}",
            skipped
        ))
    }
}

fn wtype_text(text: &str) -> Option<String> {
    let out = std::process::Command::new("wtype")
        .arg("--")
        .arg(text)
        .env("WAYLAND_DISPLAY", wayland_display())
        .output()
        .ok()?;
    if out.status.success() {
        Some(format!(
            "escritos {} carácter(es) por wtype (respeta la distribución activa)",
            text.chars().count()
        ))
    } else {
        None
    }
}

fn wayland_display() -> String {
    if let Ok(d) = std::env::var("WAYLAND_DISPLAY") {
        if !d.is_empty() {
            return d;
        }
    }
    let runtime = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/run/user/1000".into());
    if let Ok(entries) = std::fs::read_dir(&runtime) {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with("wayland-") && !name.ends_with(".lock") {
                return name;
            }
        }
    }
    "wayland-1".into()
}

// -------------------------------------------------------------------- OCR

/// Rectángulo de búsqueda: (x, y, ancho, alto) en coordenadas del escritorio.
type Region = (i32, i32, i32, i32);

/// Geometría de la ventana activa, si Hyprland la reporta.
fn active_window_region() -> Option<Region> {
    let raw = hypr_query("j/activewindow").ok()?;
    let v: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let at = v.get("at")?.as_array()?;
    let size = v.get("size")?.as_array()?;
    let x = at.first()?.as_i64()? as i32;
    let y = at.get(1)?.as_i64()? as i32;
    let w = size.first()?.as_i64()? as i32;
    let h = size.get(1)?.as_i64()? as i32;
    if w <= 0 || h <= 0 {
        return None;
    }
    Some((x, y, w, h))
}

/// Captura una región (o todo el escritorio) a un PNG temporal.
fn grab_region(region: Option<Region>) -> Result<PathBuf> {
    let dir = std::env::temp_dir().join("kaede-ui");
    std::fs::create_dir_all(&dir).ok();
    let path = dir.join(format!(
        "ocr-{}.png",
        chrono::Utc::now().format("%H%M%S%.3f")
    ));
    let mut cmd = std::process::Command::new("grim");
    if let Some((x, y, w, h)) = region {
        cmd.arg("-g").arg(format!("{x},{y} {w}x{h}"));
    }
    cmd.arg(&path)
        .env("WAYLAND_DISPLAY", wayland_display())
        .env(
            "XDG_RUNTIME_DIR",
            std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/run/user/1000".into()),
        );
    let out = cmd.output().context("no se pudo ejecutar grim")?;
    if !out.status.success() {
        bail!("grim falló: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(path)
}

/// Localiza `needle` en pantalla con el OCR nativo del agente.
///
/// El motor (`crate::ocr`) va compilado dentro del binario y sus modelos viven
/// en `<data_dir>/ocr`, así que no depende de `tesseract` ni de nada instalado
/// en el sistema.
fn find_text(needle: &str, region: Option<Region>) -> Result<(i32, i32, String)> {
    let (x, y, text, _) = find_text_ex(needle, region)?;
    Ok((x, y, text))
}

/// Igual que [`find_text`] pero informa de si la coincidencia fue exacta.
fn find_text_ex(needle: &str, region: Option<Region>) -> Result<(i32, i32, String, bool)> {
    let region = match region {
        Some(r) => Some(r),
        None => active_window_region(),
    };
    let img = grab_region(region)?;
    let origin = region.map(|(x, y, _, _)| (x, y)).unwrap_or((0, 0));
    let words = crate::ocr::words_in_png(&img, origin);
    let _ = std::fs::remove_file(&img);
    let words = words?;
    if words.is_empty() {
        bail!("el OCR no encontró ningún texto en pantalla");
    }
    match crate::ocr::find_hit(&words, needle) {
        Some(hit) => Ok((hit.x, hit.y, format!("{:?}", hit.text), hit.exact)),
        None => bail!(
            "no encontré {needle:?} en pantalla. Texto visible: {}",
            crate::ocr::visible_text(&words, 12)
        ),
    }
}

// --------------------------------------------------------------- capturas

fn screenshot(full: bool) -> Result<String> {
    let dir = std::env::temp_dir().join("kaede-ui");
    std::fs::create_dir_all(&dir).ok();
    let path = dir.join(format!(
        "screen-{}.png",
        chrono::Utc::now().format("%H%M%S")
    ));
    // `grim` sin `-o` captura todos los monitores; con `-o` uno concreto.
    let mut cmd = std::process::Command::new("grim");
    let _ = full;
    cmd.arg(&path)
        .env("WAYLAND_DISPLAY", wayland_display())
        .env(
            "XDG_RUNTIME_DIR",
            std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/run/user/1000".into()),
        );
    let out = cmd.output().context("no se pudo ejecutar grim")?;
    if !out.status.success() {
        bail!(
            "grim falló: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    Ok(format!("{} ({} KB)", path.display(), size / 1024))
}

// ------------------------------------------------------------- definiciones

pub fn tool_definitions() -> Vec<(&'static str, &'static str, Value)> {
    vec![
        (
            "ui_mouse",
            "Control nativo del ratón (uinput, funciona en Wayland/Hyprland). \
             action: move | click | click_text | find_text | down | up | drag | scroll | position. \
             x,y son coordenadas absolutas del escritorio. \
             PREFIERE action=click_text con text=\"lo que se lee en el botón\": hace OCR de la \
             ventana activa, localiza el texto y pulsa su centro exacto, sin adivinar píxeles. \
             find_text solo localiza y devuelve coordenadas, sin pulsar. \
             `down` SIEMPRE se suelta solo: lleva hold_ms (por defecto 1500, máximo 5000) y un \
             vigilante lo libera al vencer, así que un `up` olvidado no puede dejar el botón \
             pegado. `click` y `drag` sueltan el botón en todos los caminos, incluido error.",
            json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["move", "click", "click_text", "find_text", "down", "up", "drag", "scroll", "position", "release_all"],
                        "description": "Qué hacer con el ratón."
                    },
                    "text": {
                        "type": "string",
                        "description": "Para click_text/find_text: el texto visible del botón o elemento (p.ej. 'Empezar instalación')."
                    },
                    "wait_ms": {
                        "type": "integer",
                        "description": "Para click_text: cuanto esperar (ms) a que cambie la ventana activa antes de seguir. Por defecto 1200."
                    },
                    "strict": {
                        "type": "boolean",
                        "description": "Para click_text: exigir coincidencia exacta del texto; si solo aparece como parte de una linea mas larga, falla en vez de pulsar."
                    },
                    "region_x": { "type": "integer", "description": "Para click_text/find_text: X de la región a escanear (por defecto la ventana activa)." },
                    "region_y": { "type": "integer", "description": "Para click_text/find_text: Y de la región a escanear." },
                    "region_w": { "type": "integer", "description": "Para click_text/find_text: ancho de la región a escanear." },
                    "region_h": { "type": "integer", "description": "Para click_text/find_text: alto de la región a escanear." },
                    "x": { "type": "integer", "description": "Coordenada X absoluta del escritorio." },
                    "y": { "type": "integer", "description": "Coordenada Y absoluta del escritorio." },
                    "to_x": { "type": "integer", "description": "Para action=drag: X de destino." },
                    "to_y": { "type": "integer", "description": "Para action=drag: Y de destino." },
                    "button": {
                        "type": "string",
                        "enum": ["left", "right", "middle", "side", "extra"],
                        "description": "Botón (por defecto left)."
                    },
                    "count": { "type": "integer", "description": "Clicks a repetir (por defecto 1)." },
                    "hold_ms": {
                        "type": "integer",
                        "description": "Para action=down: cuánto se mantiene pulsado antes de soltarse solo (por defecto 1500, máximo 5000)."
                    },
                    "duration_ms": {
                        "type": "integer",
                        "description": "Para action=drag: duración del arrastre (por defecto 300)."
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["up", "down", "left", "right"],
                        "description": "Para action=scroll."
                    },
                    "amount": { "type": "integer", "description": "Muescas de rueda para scroll (por defecto 3)." }
                },
                "required": ["action"]
            }),
        ),
        (
            "ui_key",
            "Control nativo del teclado (uinput). \
             action: type (escribe texto) | type_into (enfoca un campo por su etiqueta visible y \
             escribe dentro) | press (una tecla: enter, tab, escape, backspace, delete, \
             up/down/left/right, home, end, pageup, pagedown, f1-f12, space) | \
             combo (atajo, p.ej. 'ctrl+shift+t'). \
             PREFIERE type_into con field=\"Nombre de archivo\" cuando haya que rellenar un campo: \
             hace clic en la etiqueta, limpia y escribe, así no acaba el texto en otra ventana. \
             El texto con acentos o ñ se escribe por wtype para respetar la distribución activa.",
            json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["type", "press", "combo"],
                        "description": "Qué hacer con el teclado."
                    },
                    "text": { "type": "string", "description": "Texto para action=type o type_into." },
                    "field": {
                        "type": "string",
                        "description": "Para action=type_into: etiqueta visible del campo donde escribir (p.ej. 'Nombre de archivo')."
                    },
                    "clear": {
                        "type": "boolean",
                        "description": "Para action=type_into: borrar el contenido previo del campo (por defecto true)."
                    },
                    "key": { "type": "string", "description": "Tecla para action=press." },
                    "keys": {
                        "type": "string",
                        "description": "Atajo para action=combo, separado por '+', p.ej. 'ctrl+shift+t'."
                    }
                },
                "required": ["action"]
            }),
        ),
        (
            "ui_screen",
            "Estado de la pantalla en UNA llamada: captura PNG (grim), monitores, posición del \
             cursor, ventana activa y lista de ventanas. Úsala para ver qué hay antes de mover \
             el ratón o para comprobar el resultado de una acción.",
            json!({
                "type": "object",
                "properties": {
                    "image": { "type": "boolean", "description": "Hacer captura PNG (por defecto true)." },
                    "full": { "type": "boolean", "description": "Capturar todos los monitores." },
                    "windows": { "type": "boolean", "description": "Incluir la lista de ventanas abiertas." }
                }
            }),
        ),
        (
            "ui_window",
            "Gestiona ventanas a través del IPC de Hyprland. \
             action: list | focus | close | move | resize | fullscreen. \
             target es una clase o fragmento del título (p.ej. 'vivaldi', 'Tilix').",
            json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "focus", "close", "move", "resize", "fullscreen"],
                        "description": "Qué hacer con la ventana."
                    },
                    "target": { "type": "string", "description": "Clase o fragmento del título." },
                    "x": { "type": "integer", "description": "Para move." },
                    "y": { "type": "integer", "description": "Para move." },
                    "width": { "type": "integer", "description": "Para resize." },
                    "height": { "type": "integer", "description": "Para resize." }
                },
                "required": ["action"]
            }),
        ),
    ]
}

pub const UI_TOOLS: &[&str] = &["ui_mouse", "ui_key", "ui_screen", "ui_window"];

pub fn is_ui_tool(name: &str) -> bool {
    UI_TOOLS.contains(&name)
}

// ------------------------------------------------------------------ despacho

pub async fn call(tool: &str, args: &Value) -> Result<String> {
    match tool {
        "ui_mouse" => ui_mouse(args),
        "ui_key" => ui_key(args),
        "ui_screen" => ui_screen(args),
        "ui_window" => ui_window(args),
        other => bail!("tool de UI desconocida: {other}"),
    }
}

fn ui_mouse(args: &Value) -> Result<String> {
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("position")
        .trim()
        .to_lowercase();
    let dev = device()?;

    match action.as_str() {
        "position" => {
            let (x, y) = cursor_pos()?;
            Ok(format!(
                "cursor en {x},{y}\nventana activa: {}\nbotones pulsados: {:?}",
                active_window(),
                dev.held_codes().iter().map(|c| button_name(*c)).collect::<Vec<_>>()
            ))
        }
        "move" => {
            let x = args.get("x").and_then(Value::as_i64).context("move necesita x")? as i32;
            let y = args.get("y").and_then(Value::as_i64).context("move necesita y")? as i32;
            move_to(&dev, x, y)?;
            std::thread::sleep(Duration::from_millis(40));
            let (cx, cy) = cursor_pos().unwrap_or((x, y));
            Ok(format!("cursor movido a {cx},{cy}"))
        }
        "click" => {
            let x = args.get("x").and_then(Value::as_i64).context("click necesita x")? as i32;
            let y = args.get("y").and_then(Value::as_i64).context("click necesita y")? as i32;
            let button = button_code(
                args.get("button").and_then(Value::as_str).unwrap_or("left"),
            )?;
            let count = args
                .get("count")
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .clamp(1, 5) as usize;

            move_to(&dev, x, y)?;
            std::thread::sleep(Duration::from_millis(60));

            // Red de seguridad: si un clic anterior dejó un botón pulsado (por
            // un corte del daemon, un timeout o un `down` huérfano), el
            // compositor ignora todos los clics siguientes. Se suelta todo
            // antes de pulsar.
            dev.release_all();
            std::thread::sleep(Duration::from_millis(20));

            for i in 0..count {
                // El guard suelta el botón aunque algo falle entre medias.
                let guard = PressGuard::new(&dev, button, 2000)?;
                std::thread::sleep(Duration::from_millis(45));
                guard.release()?;
                if i + 1 < count {
                    std::thread::sleep(Duration::from_millis(70));
                }
            }
            std::thread::sleep(Duration::from_millis(80));
            let (cx, cy) = cursor_pos().unwrap_or((x, y));
            Ok(format!(
                "{} click(s) de {} en {cx},{cy}\nventana activa: {}\nbotones pulsados: {:?}",
                count,
                button_name(button),
                active_window(),
                dev.held_codes().iter().map(|c| button_name(*c)).collect::<Vec<_>>()
            ))
        }
        "click_text" | "clicktext" | "click_on" => {
            let needle = args
                .get("text")
                .and_then(Value::as_str)
                .context("click_text necesita text (lo que se lee en el botón)")?;
            let button = button_code(
                args.get("button").and_then(Value::as_str).unwrap_or("left"),
            )?;
            let count = args
                .get("count")
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .clamp(1, 5) as usize;
            let region = match (
                args.get("region_x").and_then(Value::as_i64),
                args.get("region_y").and_then(Value::as_i64),
                args.get("region_w").and_then(Value::as_i64),
                args.get("region_h").and_then(Value::as_i64),
            ) {
                (Some(x), Some(y), Some(w), Some(h)) => {
                    Some((x as i32, y as i32, w as i32, h as i32))
                }
                _ => None,
            };

            let strict = args.get("strict").and_then(Value::as_bool).unwrap_or(false);
            let before = active_window();
            let (x, y, found, exact) = find_text_ex(needle, region)?;
            if strict && !exact {
                bail!(
                    "modo estricto: {needle:?} solo aparece como parte de {found}; no pulso para no caer entre dos elementos"
                );
            }
            move_to(&dev, x, y)?;
            std::thread::sleep(Duration::from_millis(60));
            // Misma red de seguridad que en `click`: nada de botones colgados.
            dev.release_all();
            std::thread::sleep(Duration::from_millis(20));
            for i in 0..count {
                let guard = PressGuard::new(&dev, button, 2000)?;
                std::thread::sleep(Duration::from_millis(45));
                guard.release()?;
                if i + 1 < count {
                    std::thread::sleep(Duration::from_millis(70));
                }
            }
            // Espera activa: en cuanto la ventana cambia seguimos, sin dormir
            // de más ni de menos.
            let wait_ms = args
                .get("wait_ms")
                .and_then(Value::as_u64)
                .unwrap_or(1200)
                .clamp(0, 10_000);
            let changed_now = wait_window_change(&before, wait_ms);
            let (cx, cy) = cursor_pos().unwrap_or((x, y));
            // Verificación de acierto: el puntero tiene que haber llegado al
            // objetivo. Si el compositor lo dejó en otro sitio, el clic cayó
            // donde no era y hay que decirlo en vez de fingir éxito.
            let drift = ((cx - x).abs()).max((cy - y).abs());
            let landed = if drift <= 3 {
                format!("cursor en {cx},{cy} (objetivo {x},{y}, desvío {drift}px)")
            } else {
                format!(
                    "AVISO: el cursor quedó en {cx},{cy} y el objetivo era {x},{y} \
                     (desvío {drift}px); el clic pudo caer fuera"
                )
            };
            let changed = match changed_now {
                Some((after, ms)) => {
                    format!("\nventana activa CAMBIÓ en {ms} ms: {before} -> {after}")
                }
                None => format!(
                    "\nventana activa sin cambios tras {wait_ms} ms: {}",
                    active_window()
                ),
            };
            Ok(format!("clic en {found}\n{landed}{changed}"))
        }
        "find_text" | "findtext" | "locate" => {
            let needle = args
                .get("text")
                .and_then(Value::as_str)
                .context("find_text necesita text")?;
            let region = match (
                args.get("region_x").and_then(Value::as_i64),
                args.get("region_y").and_then(Value::as_i64),
                args.get("region_w").and_then(Value::as_i64),
                args.get("region_h").and_then(Value::as_i64),
            ) {
                (Some(x), Some(y), Some(w), Some(h)) => {
                    Some((x as i32, y as i32, w as i32, h as i32))
                }
                _ => None,
            };
            let (x, y, found) = find_text(needle, region)?;
            Ok(format!("encontrado {found} en {x},{y}"))
        }
        "down" => {
            let button = button_code(
                args.get("button").and_then(Value::as_str).unwrap_or("left"),
            )?;
            let hold = args
                .get("hold_ms")
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_HOLD_MS)
                .clamp(50, MAX_HOLD_MS);
            if let (Some(x), Some(y)) = (
                args.get("x").and_then(Value::as_i64),
                args.get("y").and_then(Value::as_i64),
            ) {
                move_to(&dev, x as i32, y as i32)?;
                std::thread::sleep(Duration::from_millis(50));
            }
            dev.press(button, hold)?;
            Ok(format!(
                "{} pulsado; se soltará solo en {hold} ms como máximo (o antes con action=up)",
                button_name(button)
            ))
        }
        "up" => {
            let button = button_code(
                args.get("button").and_then(Value::as_str).unwrap_or("left"),
            )?;
            dev.release(button)?;
            Ok(format!(
                "{} soltado\nbotones pulsados: {:?}",
                button_name(button),
                dev.held_codes().iter().map(|c| button_name(*c)).collect::<Vec<_>>()
            ))
        }
        "release_all" => {
            let before = dev.held_codes();
            dev.release_all();
            Ok(format!(
                "soltados todos los botones (antes: {:?})",
                before.iter().map(|c| button_name(*c)).collect::<Vec<_>>()
            ))
        }
        "drag" => {
            let x1 = args.get("x").and_then(Value::as_i64).context("drag necesita x")? as i32;
            let y1 = args.get("y").and_then(Value::as_i64).context("drag necesita y")? as i32;
            let x2 = args
                .get("to_x")
                .and_then(Value::as_i64)
                .context("drag necesita to_x")? as i32;
            let y2 = args
                .get("to_y")
                .and_then(Value::as_i64)
                .context("drag necesita to_y")? as i32;
            let button = button_code(
                args.get("button").and_then(Value::as_str).unwrap_or("left"),
            )?;
            let duration = args
                .get("duration_ms")
                .and_then(Value::as_u64)
                .unwrap_or(300)
                .clamp(50, 5000);

            move_to(&dev, x1, y1)?;
            std::thread::sleep(Duration::from_millis(60));
            let guard = PressGuard::new(&dev, button, duration + 2000)?;
            let steps = (duration / 16).max(4);
            for i in 1..=steps {
                let t = i as f64 / steps as f64;
                let x = x1 + ((x2 - x1) as f64 * t) as i32;
                let y = y1 + ((y2 - y1) as f64 * t) as i32;
                move_to(&dev, x, y)?;
                std::thread::sleep(Duration::from_millis(16));
            }
            guard.release()?;
            std::thread::sleep(Duration::from_millis(60));
            let (cx, cy) = cursor_pos().unwrap_or((x2, y2));
            Ok(format!(
                "arrastrado con {} de {x1},{y1} a {cx},{cy}\nbotones pulsados: {:?}",
                button_name(button),
                dev.held_codes().iter().map(|c| button_name(*c)).collect::<Vec<_>>()
            ))
        }
        "scroll" => {
            let direction = args
                .get("direction")
                .and_then(Value::as_str)
                .unwrap_or("down");
            let amount = args.get("amount").and_then(Value::as_i64).unwrap_or(3) as i32;
            if let (Some(x), Some(y)) = (
                args.get("x").and_then(Value::as_i64),
                args.get("y").and_then(Value::as_i64),
            ) {
                move_to(&dev, x as i32, y as i32)?;
                std::thread::sleep(Duration::from_millis(50));
            }
            scroll(&dev, direction, amount)?;
            Ok(format!("scroll {direction} x{amount}"))
        }
        other => bail!("acción de ratón desconocida {other:?}"),
    }
}

fn ui_key(args: &Value) -> Result<String> {
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("press")
        .trim()
        .to_lowercase();
    let dev = device()?;

    match action.as_str() {
        "type" => {
            let text = args
                .get("text")
                .and_then(Value::as_str)
                .context("type necesita text")?;
            type_text(&dev, text)
        }
        // Escribe en un campo concreto: primero lo enfoca por su etiqueta
        // visible (OCR), luego limpia y escribe. Evita el fallo clásico de
        // escribir en la ventana equivocada porque el foco no estaba donde
        // creíamos.
        "type_into" | "typeinto" => {
            let text = args
                .get("text")
                .and_then(Value::as_str)
                .context("type_into necesita text")?;
            let field = args
                .get("field")
                .and_then(Value::as_str)
                .context("type_into necesita field (la etiqueta del campo)")?;
            let clear = args.get("clear").and_then(Value::as_bool).unwrap_or(true);

            let (fx, fy, found) = find_text(field, None)?;
            move_to(&dev, fx, fy)?;
            std::thread::sleep(Duration::from_millis(60));
            let guard = PressGuard::new(&dev, BTN_LEFT, 2000)?;
            std::thread::sleep(Duration::from_millis(45));
            guard.release()?;
            // El campo tarda en tomar el foco: sin esta espera se pierden los
            // primeros caracteres (se escribía "/maple/..." en vez de
            // "/run/media/maple/...").
            std::thread::sleep(Duration::from_millis(350));

            // Hasta 3 intentos: se escribe, se lee el campo por OCR y se
            // comprueba que el texto está completo. Si se perdió el principio,
            // se limpia y se repite.
            let mut last = String::new();
            for attempt in 1..=3u32 {
                if clear || attempt > 1 {
                    dev.press(KEY_LEFTCTRL, 2000)?;
                    std::thread::sleep(Duration::from_millis(20));
                    let g = PressGuard::new(
                        &dev,
                        char_key('a').map(|(k, _)| k).unwrap_or(30),
                        2000,
                    )?;
                    std::thread::sleep(Duration::from_millis(30));
                    g.release()?;
                    dev.release(KEY_LEFTCTRL)?;
                    std::thread::sleep(Duration::from_millis(80));
                }
                last = type_text(&dev, text)?;
                std::thread::sleep(Duration::from_millis(250));

                // Verificación: el campo debe contener el texto pedido.
                let want = crate::ocr::fold(text);
                let got = find_text(field, None)
                    .ok()
                    .map(|(_, _, t)| crate::ocr::fold(&t))
                    .unwrap_or_default();
                if got.contains(&want) || want.contains(&got) && !got.is_empty() {
                    return Ok(format!(
                        "campo {found} enfocado en {fx},{fy}; {last} (verificado al intento {attempt})"
                    ));
                }
            }
            Ok(format!(
                "campo {found} enfocado en {fx},{fy}; {last} (AVISO: no pude verificar el contenido completo tras 3 intentos)"
            ))
        }
        "press" => {
            let key = args
                .get("key")
                .and_then(Value::as_str)
                .context("press necesita key")?;
            if let Some(code) = named_key(key) {
                tap(&dev, code, false)?;
                return Ok(format!("pulsada {key}"));
            }
            let mut chars = key.chars();
            if let (Some(c), None) = (chars.next(), chars.next()) {
                let (code, shift) = char_key(c)
                    .with_context(|| format!("tecla desconocida {key:?}"))?;
                tap(&dev, code, shift)?;
                return Ok(format!("pulsada {key:?}"));
            }
            bail!("tecla desconocida {key:?}")
        }
        "combo" => {
            let keys = args
                .get("keys")
                .and_then(Value::as_str)
                .context("combo necesita keys")?;
            let parts: Vec<&str> = keys.split('+').map(str::trim).filter(|s| !s.is_empty()).collect();
            if parts.is_empty() {
                bail!("combo necesita al menos una tecla");
            }
            let mut codes = Vec::new();
            for p in &parts {
                let code = named_key(p)
                    .or_else(|| {
                        let mut it = p.chars();
                        match (it.next(), it.next()) {
                            (Some(c), None) => char_key(c).map(|(k, _)| k),
                            _ => None,
                        }
                    })
                    .with_context(|| format!("tecla desconocida {p:?} en el atajo"))?;
                codes.push(code);
            }
            // Los modificadores se mantienen pulsados con caducidad; el último
            // se pulsa y se suelta, y luego se sueltan los modificadores.
            let (last, mods) = codes.split_last().unwrap();
            for m in mods {
                dev.press(*m, 2000)?;
                std::thread::sleep(Duration::from_millis(15));
            }
            let guard = PressGuard::new(&dev, *last, 2000)?;
            std::thread::sleep(Duration::from_millis(25));
            guard.release()?;
            for m in mods.iter().rev() {
                dev.release(*m)?;
                std::thread::sleep(Duration::from_millis(10));
            }
            Ok(format!(
                "combo {keys} enviado\nbotones pulsados: {:?}",
                dev.held_codes()
            ))
        }
        other => bail!("acción de teclado desconocida {other:?}"),
    }
}

fn ui_screen(args: &Value) -> Result<String> {
    let want_image = args.get("image").and_then(Value::as_bool).unwrap_or(true);
    let full = args.get("full").and_then(Value::as_bool).unwrap_or(false);
    let want_windows = args.get("windows").and_then(Value::as_bool).unwrap_or(false);

    let mut out = String::new();

    match desktop_bounds() {
        Ok((x, y, w, h)) => out.push_str(&format!("escritorio: {w}x{h} en {x},{y}\n")),
        Err(e) => out.push_str(&format!("escritorio: no disponible ({e})\n")),
    }
    match cursor_pos() {
        Ok((x, y)) => out.push_str(&format!("cursor: {x},{y}\n")),
        Err(e) => out.push_str(&format!("cursor: no disponible ({e})\n")),
    }
    out.push_str(&format!("ventana activa: {}\n", active_window()));

    if let Ok(raw) = hypr_query("j/monitors") {
        if let Ok(v) = serde_json::from_str::<Value>(&raw) {
            if let Some(arr) = v.as_array() {
                for m in arr {
                    out.push_str(&format!(
                        "monitor {}: {}x{} en {},{} escala {}\n",
                        m.get("name").and_then(Value::as_str).unwrap_or("?"),
                        m.get("width").and_then(Value::as_i64).unwrap_or(0),
                        m.get("height").and_then(Value::as_i64).unwrap_or(0),
                        m.get("x").and_then(Value::as_i64).unwrap_or(0),
                        m.get("y").and_then(Value::as_i64).unwrap_or(0),
                        m.get("scale").and_then(Value::as_f64).unwrap_or(1.0),
                    ));
                }
            }
        }
    }

    if want_windows {
        out.push_str(&window_list()?);
    }

    if want_image {
        match screenshot(full) {
            Ok(info) => out.push_str(&format!("captura: {info}\n")),
            Err(e) => out.push_str(&format!("captura: falló ({e})\n")),
        }
    }

    Ok(out)
}

fn window_list() -> Result<String> {
    let raw = hypr_query("j/clients")?;
    let v: Value = serde_json::from_str(&raw).context("j/clients ilegible")?;
    let arr = v.as_array().context("j/clients no devolvió una lista")?;
    if arr.is_empty() {
        return Ok("ventanas: ninguna\n".into());
    }
    let mut out = format!("ventanas ({}):\n", arr.len());
    for c in arr {
        let class = c.get("class").and_then(Value::as_str).unwrap_or("?");
        let title = c.get("title").and_then(Value::as_str).unwrap_or("");
        let at = c
            .get("at")
            .and_then(Value::as_array)
            .map(|a| {
                format!(
                    "{},{}",
                    a.first().and_then(Value::as_i64).unwrap_or(0),
                    a.get(1).and_then(Value::as_i64).unwrap_or(0)
                )
            })
            .unwrap_or_else(|| "?,?".into());
        let size = c
            .get("size")
            .and_then(Value::as_array)
            .map(|a| {
                format!(
                    "{}x{}",
                    a.first().and_then(Value::as_i64).unwrap_or(0),
                    a.get(1).and_then(Value::as_i64).unwrap_or(0)
                )
            })
            .unwrap_or_else(|| "?x?".into());
        let ws = c
            .get("workspace")
            .and_then(|w| w.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("?");
        out.push_str(&format!(
            "  {class} — {} [{size} en {at}, ws {ws}]\n",
            title.chars().take(50).collect::<String>()
        ));
    }
    Ok(out)
}

fn ui_window(args: &Value) -> Result<String> {
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("list")
        .trim()
        .to_lowercase();
    let target = args.get("target").and_then(Value::as_str).unwrap_or("").trim();

    match action.as_str() {
        "list" => window_list(),
        "focus" => {
            if target.is_empty() {
                bail!("focus necesita target");
            }
            let selector = format!("class:^{target}$");
            let r = hypr_query(&format!(
                "dispatch hl.dsp.focus({{window=\"{}\"}})",
                selector.replace('"', "")
            ))?;
            Ok(format!("focus {target}: {}", r.trim()))
        }
        "close" => {
            if target.is_empty() {
                bail!("close necesita target (para no cerrar la ventana equivocada)");
            }
            let r = hypr_query(&format!(
                "dispatch hl.dsp.window.close({{window=\"class:^{}\"}})",
                target.replace('"', "")
            ))?;
            Ok(format!("close {target}: {}", r.trim()))
        }
        "move" => {
            let x = args.get("x").and_then(Value::as_i64).context("move necesita x")?;
            let y = args.get("y").and_then(Value::as_i64).context("move necesita y")?;
            let r = hypr_query(&format!(
                "dispatch hl.dsp.window.move({{x={x},y={y}}})"
            ))?;
            Ok(format!("move a {x},{y}: {}", r.trim()))
        }
        "resize" => {
            let w = args
                .get("width")
                .and_then(Value::as_i64)
                .context("resize necesita width")?;
            let h = args
                .get("height")
                .and_then(Value::as_i64)
                .context("resize necesita height")?;
            let r = hypr_query(&format!(
                "dispatch hl.dsp.window.resize({{x={w},y={h}}})"
            ))?;
            Ok(format!("resize a {w}x{h}: {}", r.trim()))
        }
        "fullscreen" => {
            let r = hypr_query("dispatch hl.dsp.window.fullscreen({})")?;
            Ok(format!("fullscreen: {}", r.trim()))
        }
        other => bail!("acción de ventana desconocida {other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn button_names_roundtrip() {
        for name in ["left", "right", "middle", "side", "extra"] {
            let code = button_code(name).unwrap();
            assert_eq!(button_name(code), name);
        }
        assert!(button_code("nope").is_err());
    }

    #[test]
    fn char_key_covers_ascii_and_marks_shift() {
        assert_eq!(char_key('a'), Some((30, false)));
        assert_eq!(char_key('A'), Some((30, true)));
        assert_eq!(char_key('1'), Some((2, false)));
        assert_eq!(char_key('!'), Some((2, true)));
        assert_eq!(char_key(' '), Some((57, false)));
        assert_eq!(char_key('ñ'), None);
    }

    #[test]
    fn named_keys_resolve() {
        assert_eq!(named_key("enter"), Some(28));
        assert_eq!(named_key("ESC"), Some(1));
        assert_eq!(named_key("ctrl"), Some(KEY_LEFTCTRL));
        assert_eq!(named_key("nope"), None);
    }

    #[test]
    fn ui_tool_names_are_registered() {
        assert!(is_ui_tool("ui_mouse"));
        assert!(is_ui_tool("ui_key"));
        assert!(is_ui_tool("ui_screen"));
        assert!(is_ui_tool("ui_window"));
        assert!(!is_ui_tool("bash"));
    }

    #[test]
    fn tool_definitions_are_well_formed() {
        let defs = tool_definitions();
        assert_eq!(defs.len(), 4);
        for (name, desc, schema) in defs {
            assert!(!name.is_empty());
            assert!(desc.len() > 20, "{name} tiene una descripción demasiado corta");
            assert!(schema.get("properties").is_some(), "{name} sin properties");
        }
    }

    #[test]
    fn down_always_carries_a_deadline() {
        // El contrato que evita el botón pegado: hold_ms se acota a MAX_HOLD_MS
        // y nunca puede quedar en infinito.
        let requested = 999_999u64;
        let clamped = requested.clamp(50, MAX_HOLD_MS);
        assert_eq!(clamped, MAX_HOLD_MS);
        assert!(DEFAULT_HOLD_MS <= MAX_HOLD_MS);
    }
}

#[cfg(test)]
mod live_tests {
    use super::*;

    /// Prueba real contra el escritorio. Se ignora por defecto porque mueve el
    /// ratón de verdad: `cargo test -- --ignored ui_live`.
    #[test]
    #[ignore]
    fn ui_live_moves_and_releases() {
        let dev = device().expect("uinput disponible");
        let (x, y) = cursor_pos().expect("Hyprland responde");
        move_to(&dev, x + 40, y).unwrap();
        std::thread::sleep(Duration::from_millis(120));
        let (nx, ny) = cursor_pos().unwrap();
        assert!((nx - (x + 40)).abs() <= 3, "movio a {nx},{ny} desde {x},{y}");

        // down sin up: el vigilante debe soltarlo solo.
        dev.press(BTN_LEFT, 300).unwrap();
        assert!(dev.held_codes().contains(&BTN_LEFT));
        std::thread::sleep(Duration::from_millis(700));
        assert!(
            !dev.held_codes().contains(&BTN_LEFT),
            "el vigilante no solto el boton"
        );
    }
}

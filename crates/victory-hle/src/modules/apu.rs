//! The console's audio decoder (`xapu.dll`): Opus packets in, float PCM out.
//!
//! A title connects once for one kind of processing, gets a block of memory
//! for its packets and output, and then queues per-stream commands
//! (activate, process, reset, deactivate) and dequeues one result per
//! command. We decode each command when it is queued, so its result is ready
//! at once; the order of results is the order of commands.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::Mutex;

use opus_pure::OpusDecoder;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

/// Processing kinds; only plain decoding is implemented.
const DECODE_OPUS: u32 = 1;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

/// Command option: signal the connection's event when the result is ready.
const SIGNAL: u32 = 1;
/// Connect options.
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// The longest Opus packet duration at 48 kHz (120 ms).
const MAX_FRAMES: usize = 5760;

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: HANDLE,
}

/// What every command starts with, and what its result echoes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

pub struct Connection {
    memory: *mut u8,
    layout: Layout,
    event: HANDLE,
    options: u32,
    per_stream: u32,
    state: Mutex<State>,
    /// The streams' decoders. With `ahead` the layer's thread runs the
    /// commands under this lock; else the enqueue does, under `state`'s too.
    work: Mutex<Vec<Option<Dec>>>,
    /// Commands run off the title's threads (`VICTORY_APU_AHEAD`, [`ahead`]).
    ahead: bool,
}

/// An Opus stream's decoder: libopus 1.5.2 (`victory_opus`, built from its
/// sources with its x86 fast paths chosen at run time) unless
/// `VICTORY_OPUS=pure` asks for opus-pure. The packets cost 220-355 ms of
/// the title's threads a second with opus-pure (run log 5.53). After
/// LARP-no-rtx v1.3.8 (`LARP_OPUS=lib`).
enum Dec {
    Pure(OpusDecoder),
    Lib(victory_opus::Decoder),
}

fn pure_opus() -> bool {
    static PURE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PURE.get_or_init(|| {
        let pure = std::env::var("VICTORY_OPUS").is_ok_and(|v| v.trim() == "pure");
        tracing::info!(decoder = if pure { "opus-pure" } else { "libopus 1.5.2" }, "audio decoder: Opus packets (VICTORY_OPUS=pure for opus-pure)");
        pure
    })
}

impl Dec {
    fn new(rate: u32, channels: usize) -> Result<Dec, ()> {
        if pure_opus() {
            OpusDecoder::new(rate as _, channels).map(Dec::Pure).map_err(|_| ())
        } else {
            victory_opus::Decoder::new(rate, channels).map(Dec::Lib).map_err(|_| ())
        }
    }

    fn channels(&self) -> usize {
        match self {
            Dec::Pure(d) => d.channels(),
            Dec::Lib(d) => d.channels(),
        }
    }

    fn reset_state(&mut self) -> Result<(), ()> {
        match self {
            Dec::Pure(d) => d.reset_state().map(|_| ()).map_err(|_| ()),
            Dec::Lib(d) => d.reset_state().map_err(|_| ()),
        }
    }

    fn decode(&mut self, packet: &[u8], max_frames: usize, pcm: &mut [f32]) -> Result<usize, ()> {
        match self {
            Dec::Pure(d) => d.decode(packet, max_frames, pcm).map_err(|_| ()),
            Dec::Lib(d) => d.decode(packet, max_frames, pcm).map_err(|_| ()),
        }
    }
}

struct State {
    /// Results not yet dequeued, per stream (also of commands not run yet).
    queued: Vec<u32>,
    results: VecDeque<ApuResult>,
    /// With `ahead`: commands queued and not run yet, in order, after
    /// `results`; and whether one is being run (off `pending`, its result
    /// not yet in `results`).
    pending: VecDeque<(Cmd, ApuResult)>,
    running: bool,
    commands: u32,
    dequeued: u32,
}

/// A command as queued, to run in queue order.
enum Cmd {
    Activate(u32),
    Deactivate,
    Reset,
    Notify,
    Process(Process),
}

// SAFETY: the raw pointers are title addresses the title keeps until it has
// dequeued the command's result (the console's decoder runs commands after
// the enqueue too).
unsafe impl Send for Cmd {}

fn lock(c: &Connection) -> std::sync::MutexGuard<'_, State> {
    c.state.lock().unwrap_or_else(|e| e.into_inner())
}

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let input = unsafe { &*input };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    if input.process != DECODE_OPUS {
        // shortcut: rate conversion (decode-convert, PCM convert) is not
        // implemented; add a resampler if a title connects for it.
        tracing::warn!(
            process = input.process,
            "audio decoder: processing kind not implemented"
        );
        return E_NOTIMPL;
    }
    if input.frames_per_output != 0 {
        return E_INVALIDARG;
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        // SAFETY: plain auto-reset event, no name.
        unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) }
    } else {
        std::ptr::null_mut()
    };
    let streams = input.streams as usize;
    tracing::info!(
        streams,
        memory = input.memory,
        options = input.options,
        "audio decoder connected"
    );
    let connection = Box::new(Connection {
        memory,
        layout,
        event,
        options: input.options,
        per_stream: input.commands_per_stream,
        state: Mutex::new(State {
            queued: vec![0; streams],
            results: VecDeque::new(),
            pending: VecDeque::new(),
            running: false,
            commands: 0,
            dequeued: 0,
        }),
        work: Mutex::new((0..streams).map(|_| None).collect()),
        ahead: ahead::on(),
    });
    if connection.ahead {
        ahead::listed(std::ptr::from_ref(&*connection) as usize, true);
    }
    // SAFETY: checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(connection));
    }
    S_OK
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // No thread of ours runs its commands from here on: off the list, then
    // the decoders' lock, which the thread holds while it runs them.
    ahead::listed(handle as usize, false);
    // SAFETY: made by `XApuConnect`; disconnected once.
    let connection = unsafe { Box::from_raw(handle) };
    drop(connection.work.lock().unwrap_or_else(|e| e.into_inner()));
    if !connection.event.is_null() {
        // SAFETY: our event.
        unsafe { CloseHandle(connection.event) };
    }
    // SAFETY: allocated in `XApuConnect` with this layout.
    unsafe { std::alloc::dealloc(connection.memory, connection.layout) };
    S_OK
}

/// Opus packets decoded on the title's threads, for a log line every 10 s:
/// how many and the time they took (run log 5.53: whether to move them off
/// those threads or decode with libopus, as LARP-no-rtx does).
fn note_decode(took: std::time::Duration, on_title: bool) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static N: AtomicU64 = AtomicU64::new(0);
    static US: AtomicU64 = AtomicU64::new(0);
    static MAX: AtomicU64 = AtomicU64::new(0);
    // Of them run on the title's threads (enqueue, or a dequeue that found
    // the result not there yet): count and microseconds.
    static TITLE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let us = took.as_micros() as u64;
    N.fetch_add(1, Relaxed);
    US.fetch_add(us, Relaxed);
    MAX.fetch_max(us, Relaxed);
    if on_title {
        TITLE[0].fetch_add(1, Relaxed);
        TITLE[1].fetch_add(us, Relaxed);
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let due = last.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(10));
    if !due {
        return;
    }
    let span = last.map_or(10.0, |t| t.elapsed().as_secs_f64());
    *last = Some(std::time::Instant::now());
    drop(last);
    let (n, us, max) = (N.swap(0, Relaxed), US.swap(0, Relaxed), MAX.swap(0, Relaxed));
    tracing::info!(
        packets = n,
        ms = us as f64 / 1000.0,
        ms_per_second = us as f64 / 1000.0 / span,
        max_us = max,
        on_title_threads = TITLE[0].swap(0, Relaxed),
        title_ms_per_second = TITLE[1].swap(0, Relaxed) as f64 / 1000.0 / span,
        "audio decoder: commands run (Opus decodes)"
    );
}

pub extern "system" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`; every command starts with an id.
    let (connection, id) = unsafe { (&*handle, command.read_unaligned()) };
    let mut state = lock(connection);
    let stream = id.stream as usize;
    if stream >= state.queued.len() {
        return INVALID_STREAM;
    }
    if state.queued[stream] >= connection.per_stream {
        return QUEUE_FULL;
    }
    let cmd = match id.kind {
        // SAFETY: an activate command is this struct.
        ACTIVATE => Cmd::Activate(unsafe { command.cast::<Activate>().read_unaligned() }.channels),
        DEACTIVATE => Cmd::Deactivate,
        RESET => Cmd::Reset,
        NOTIFY => Cmd::Notify,
        // SAFETY: a process command is this struct.
        PROCESS => Cmd::Process(unsafe { command.cast::<Process>().read_unaligned() }),
        _ => return INVALID_COMMAND,
    };
    let result = ApuResult {
        id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: S_OK,
        frames: 0,
        output_length: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_length: 0,
        input: std::ptr::null(),
    };
    state.queued[stream] += 1;
    state.commands = state.commands.wrapping_add(1);
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.commands) };
    }
    if connection.ahead {
        // Run by the layer's thread, in order; a dequeue that finds the
        // result not there yet runs it itself.
        state.pending.push_back((cmd, result));
        drop(state);
        ahead::give(handle as usize);
    } else {
        let mut decs = connection.work.lock().unwrap_or_else(|e| e.into_inner());
        let mut result = result;
        let started = std::time::Instant::now();
        run(cmd, &mut decs[stream], connection.options, &mut result);
        note_decode(started.elapsed(), true);
        drop(decs);
        state.results.push_back(result);
    }
    if id.options & SIGNAL != 0 && !connection.event.is_null() {
        // SAFETY: our event.
        unsafe { SetEvent(connection.event) };
    }
    S_OK
}

/// Runs one command on its stream's decoder.
fn run(cmd: Cmd, decoder: &mut Option<Dec>, options: u32, result: &mut ApuResult) {
    match cmd {
        Cmd::Activate(channels) => {
            let stream = { result.id }.stream;
            tracing::debug!(stream, channels, "Opus stream activated");
            result.error = if decoder.is_some() {
                ALREADY_ACTIVE
            } else {
                match Dec::new(48_000, channels as usize) {
                    Ok(d) if (1..=2).contains(&channels) => {
                        *decoder = Some(d);
                        S_OK
                    }
                    _ => E_INVALIDARG,
                }
            };
        }
        Cmd::Deactivate => *decoder = None,
        Cmd::Reset => {
            if let Some(d) = decoder {
                let _ = d.reset_state();
            }
        }
        Cmd::Notify => {}
        Cmd::Process(command) => match decoder {
            Some(d) => process(d, options, &command, result),
            None => result.error = INVALID_STREAM,
        },
    }
}
/// Decodes one packet into the command's output buffer, keeping the frames
/// from `first_frame` on, at most `frame_count` of them.
fn process(decoder: &mut Dec, options: u32, command: &Process, result: &mut ApuResult) {
    let channels = decoder.channels();
    let (input, input_length) = (command.input, command.input_length);
    let (output, output_length) = (command.output, command.output_length);
    result.input = input;
    result.input_length = input_length;
    result.output = output;
    if input.is_null() || output.is_null() || input_length == 0 {
        result.error = E_INVALIDARG;
        return;
    }
    // SAFETY: the title's packet in its connection memory.
    let packet = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
    let mut pcm = vec![0f32; MAX_FRAMES * channels];
    let decoded = match decoder.decode(packet, MAX_FRAMES, &mut pcm) {
        Ok(n) => n,
        Err(_) => {
            result.error = BAD_PACKET;
            return;
        }
    };
    let first = (command.first_frame as usize).min(decoded);
    let frames = (decoded - first)
        .min(command.frame_count as usize)
        .min(output_length as usize / (4 * channels));
    let kept = &pcm[first * channels..(first + frames) * channels];
    // SAFETY: the title's output buffer holds `output_length` bytes.
    let out = unsafe { std::slice::from_raw_parts_mut(output.cast::<f32>(), frames * channels) };
    if options & DEINTERLEAVED_OUTPUT != 0 && channels == 2 {
        for (i, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
            (out[i], out[frames + i]) = (frame[0], frame[1]);
        }
    } else {
        out.copy_from_slice(kept);
    }
    result.frames = frames as u32;
    result.output_length = (frames * channels * 4) as u32;
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let connection = unsafe { &*handle };
    let mut state = lock(connection);
    // The next result's command not run yet: run it here (after the one the
    // thread may be running, which the decoders' lock waits for).
    if connection.ahead && state.results.is_empty() && (state.running || !state.pending.is_empty()) {
        drop(state);
        let mut decs = connection.work.lock().unwrap_or_else(|e| e.into_inner());
        if lock(connection).results.is_empty() {
            ahead::run_next(connection, &mut decs, false);
        }
        drop(decs);
        state = lock(connection);
    }
    let Some(result) = state.results.pop_front() else {
        return PENDING_RESULTS;
    };
    let stream = result.id.stream as usize;
    state.queued[stream] -= 1;
    state.dequeued = state.dequeued.wrapping_add(1);
    // SAFETY: the title passes room for one result.
    unsafe { out.write_unaligned(result) };
    S_OK
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: a connection from `XApuConnect`.
    let state = lock(unsafe { &*handle });
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.dequeued) };
    }
    // A queued command's result is there for the dequeue, which runs it if
    // the thread has not.
    (state.results.len() + state.pending.len() + usize::from(state.running)) as u32
}

/// `VICTORY_APU_AHEAD` (on unless `0`): the title's audio commands (the Opus
/// decodes: 220-355 ms of its threads a second, run log 5.53) are run after
/// the enqueue by a thread of the layer's, below normal priority, on the
/// low-power cores the title is kept off where there are such
/// (`placement::idle_low_power`), in queue order per connection; a dequeue
/// that finds its result not run yet runs it on the title's thread as before.
/// The title keeps a command's input and output memory until it has dequeued
/// its result, so the order of results and what they hold are as before.
/// After LARP-no-rtx v1.3.8 (`LARP_APU_AHEAD`).
mod ahead {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub(super) fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            let on = std::env::var("VICTORY_APU_AHEAD").map_or(true, |v| v.trim() != "0");
            tracing::info!(on, "audio decoder: commands run off the title's threads (VICTORY_APU_AHEAD)");
            on
        })
    }

    /// Live connections (their addresses) and the line to the thread.
    static LIVE: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    static LINE: std::sync::OnceLock<std::sync::mpsc::Sender<usize>> = std::sync::OnceLock::new();
    /// Commands run by the thread and by a dequeue (on the title's thread).
    pub(super) static RUN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    pub(super) fn listed(connection: usize, live: bool) {
        let mut l = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        if live {
            l.push(connection);
        } else {
            l.retain(|&c| c != connection);
        }
    }

    fn place_this_thread() {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask, SetThreadPriority};
        let mask = crate::modules::placement::idle_low_power();
        // SAFETY: this thread's pseudo handle; a documented priority
        // (below normal) and a mask of processors this process may use.
        unsafe {
            SetThreadPriority(GetCurrentThread(), -1);
            if mask != 0 {
                SetThreadAffinityMask(GetCurrentThread(), mask as usize);
            }
        }
        tracing::info!(low_power_cores = format_args!("{mask:#x}"), "audio decoder: the commands' thread placed");
    }

    /// A command of `connection` was queued: the thread runs what it has queued.
    pub(super) fn give(connection: usize) {
        let line = LINE.get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::channel::<usize>();
            let _ = std::thread::Builder::new().name("victory-apu".into()).spawn(move || {
                place_this_thread();
                while let Ok(c) = rx.recv() {
                    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
                    if !live.contains(&c) {
                        continue;
                    }
                    // SAFETY: a live connection: its disconnect takes it off
                    // `LIVE` and then waits for its `work` lock, taken here
                    // before `LIVE` is let go.
                    let connection = unsafe { &*(c as *const Connection) };
                    let mut decs = connection.work.lock().unwrap_or_else(|e| e.into_inner());
                    drop(live);
                    while run_next(connection, &mut decs, true) {}
                }
            });
            tx
        });
        let _ = line.send(connection);
    }

    /// Runs the first command of `c` not run yet (the caller holds `decs`,
    /// the connection's `work` lock); false if none was waiting.
    pub(super) fn run_next(c: &Connection, decs: &mut [Option<Dec>], worker: bool) -> bool {
        let Some((cmd, mut result)) = ({
            let mut st = lock(c);
            let next = st.pending.pop_front();
            st.running = next.is_some();
            next
        }) else {
            return false;
        };
        let stream = result.id.stream as usize;
        let started = std::time::Instant::now();
        if let Some(decoder) = decs.get_mut(stream) {
            run(cmd, decoder, c.options, &mut result);
        }
        note_decode(started.elapsed(), !worker);
        RUN[usize::from(!worker)].fetch_add(1, Relaxed);
        let mut st = lock(c);
        st.results.push_back(result);
        st.running = false;
        true
    }
}
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus_pure::{Application, OpusEncoder};

    fn id(kind: u32, stream: u32) -> CommandId {
        CommandId {
            kind,
            stream,
            sequence: 7,
            options: 0,
            context: 0x1234,
        }
    }

    #[test]
    fn decodes_opus_as_the_title_drives_it() {
        assert_eq!(size_of::<ApuResult>(), 0x50);
        // 256 mono/stereo streams, two commands each, as the title connects.
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 256,
            commands_per_stream: 2,
            memory: 0x10_4000,
            frames_per_output: 0,
            options: 1,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();

        let activate = Activate {
            id: id(ACTIVATE, 3),
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );

        // A 20 ms stereo packet of a 440 Hz tone.
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let process = Process {
            id: id(PROCESS, 3),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: base,
            output_length: 0xf00 * 2,
            output: base.wrapping_add(0x14000),
        };
        let mut total = 0;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            S_OK
        );
        assert_eq!(total, 2);
        // Two results queued for stream 3: its queue is full.
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            QUEUE_FULL
        );
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 2);

        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let first = unsafe { result.assume_init() };
        let (kind, error, context) = (first.id.kind, first.error, first.id.context);
        assert_eq!((kind, error, context), (ACTIVATE, S_OK, 0x1234));
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let decoded = unsafe { result.assume_init() };
        let (kind, error, frames, length) = (
            decoded.id.kind,
            decoded.error,
            decoded.frames,
            decoded.output_length,
        );
        assert_eq!((kind, error, frames, length), (PROCESS, S_OK, 960, 960 * 8));
        // SAFETY: the decoder wrote 960 stereo frames there.
        let pcm =
            unsafe { std::slice::from_raw_parts(base.wrapping_add(0x14000).cast::<f32>(), 1920) };
        let energy: f32 = pcm.iter().map(|s| s * s).sum::<f32>() / 1920.0;
        assert!(energy > 0.01, "decoded a tone, energy {energy}");
        assert_eq!(
            XApuDequeueResult(handle, result.as_mut_ptr()),
            PENDING_RESULTS
        );
        let mut dequeued = 0;
        assert_eq!(XApuGetResultCount(handle, &mut dequeued), 0);
        assert_eq!(dequeued, 2);

        // A process on a stream that was never activated fails in its result.
        let mut stray = process;
        stray.id.stream = 4;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const stray).cast(), &mut total),
            S_OK
        );
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let error = unsafe { result.assume_init() }.error;
        assert_eq!(error, INVALID_STREAM);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    /// Not a check: how long a 20 ms stereo packet takes to decode with each
    /// decoder, and the per-packet buffer process makes (run log 5.53).
    /// cargo test --release -p victory-hle decode_speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn decode_speed() {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        let packet = &packet[..n];
        const N: u32 = 20_000;
        let mut pcm = vec![0f32; MAX_FRAMES * 2];
        let mut pure = OpusDecoder::new(48_000, 2).unwrap();
        let t = std::time::Instant::now();
        for _ in 0..N {
            pure.decode(packet, MAX_FRAMES, &mut pcm).unwrap();
        }
        let pure_us = t.elapsed().as_secs_f64() * 1e6 / f64::from(N);
        let mut lib = victory_opus::Decoder::new(48_000, 2).unwrap();
        let t = std::time::Instant::now();
        for _ in 0..N {
            lib.decode(packet, MAX_FRAMES, &mut pcm).unwrap();
        }
        let lib_us = t.elapsed().as_secs_f64() * 1e6 / f64::from(N);
        let t = std::time::Instant::now();
        let mut sum = 0f32;
        for _ in 0..N {
            let v = vec![0f32; MAX_FRAMES * 2];
            sum += v[7];
        }
        let alloc_us = t.elapsed().as_secs_f64() * 1e6 / f64::from(N);
        println!("bytes {n}: opus-pure {pure_us:.1} us, libopus {lib_us:.1} us, buffer {alloc_us:.2} us ({sum})");
    }}

package sh.zeron.android.voice

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import java.io.ByteArrayOutputStream
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Lightweight 16 kHz mono PCM16 LE recorder for offline TinyASR dictation.
 * Callers must check RECORD_AUDIO permission before invoking [start].
 */
class LocalDictationRecorder {
    private val recording = AtomicBoolean(false)
    private var worker: Thread? = null
    private var buffer = ByteArrayOutputStream()
    private val lock = Any()

    val isRecording: Boolean get() = recording.get()

    @SuppressLint("MissingPermission")
    fun start(): Result<Unit> = runCatching {
        if (recording.get()) error("Already recording")
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        require(minBuf > 0) { "Microphone buffer unavailable ($minBuf)" }
        val bufSize = maxOf(minBuf * 2, SAMPLE_RATE) // >= 0.5s buffer
        val recorder = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            bufSize,
        )
        check(recorder.state == AudioRecord.STATE_INITIALIZED) {
            recorder.release()
            "Could not initialize microphone"
        }
        synchronized(lock) {
            buffer = ByteArrayOutputStream(SAMPLE_RATE * 2 * 4)
        }
        recording.set(true)
        recorder.startRecording()
        val maxBytes = SAMPLE_RATE * 2 * MAX_SECONDS
        val t = Thread({
            val chunk = ByteArray(4096)
            try {
                while (recording.get()) {
                    val read = recorder.read(chunk, 0, chunk.size)
                    if (read > 0) {
                        synchronized(lock) {
                            val remain = maxBytes - buffer.size()
                            if (remain <= 0) {
                                recording.set(false)
                            } else {
                                buffer.write(chunk, 0, minOf(read, remain))
                            }
                        }
                    } else if (read < 0) {
                        recording.set(false)
                    }
                }
            } finally {
                runCatching { recorder.stop() }
                runCatching { recorder.release() }
            }
        }, "tinyasr-recorder")
        t.isDaemon = true
        worker = t
        t.start()
    }

    fun stop(): ByteArray {
        recording.set(false)
        val t = worker
        worker = null
        runCatching { t?.join(2000) }
        return synchronized(lock) {
            val out = buffer.toByteArray()
            buffer.reset()
            out
        }
    }

    fun cancel() {
        recording.set(false)
        val t = worker
        worker = null
        runCatching { t?.join(500) }
        synchronized(lock) { buffer.reset() }
    }

    companion object {
        const val SAMPLE_RATE = 16_000
        const val MAX_SECONDS = 60
    }
}

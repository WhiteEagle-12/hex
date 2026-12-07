package ly.anoma.hex.typing

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.Log
import ly.anoma.hex.speech.ModelStore
import ly.anoma.hex.speech.SpeechModel
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/** JNI bridge to libhextypinglm.so (HexTypingLM-38M Q8_0 Llama-GQA). Loaded lazily only when enabled & verified. */
internal object TypingLMNative {
    init { System.loadLibrary("hextypinglm") }
    external fun open(path: String, threads: Int): Long
    external fun close(handle: Long)
    external fun tokenizerBounds(handle: Long): LongArray?
    external fun prefetch(handle: Long, tokens: IntArray): FloatArray?
    external fun scoreClause(handle: Long, tokens: IntArray, fromPos: Int): Double
}

/** How a left context is named so boundary prefetch odds are found by every keystroke of the next word. */
internal object TypingLMContext {
    const val MAX_CHARACTERS = 160

    fun key(leftContext: String): String {
        val tailWindow = if (leftContext.length > 2 * MAX_CHARACTERS) leftContext.takeLast(2 * MAX_CHARACTERS) else leftContext
        val nl = tailWindow.lastIndexOf('\n')
        val line = if (nl >= 0) tailWindow.substring(nl + 1) else tailWindow
        val trimmed = plain(line).trim { it == ' ' || it == '\t' }
        if (trimmed.length <= MAX_CHARACTERS) return trimmed
        val tail = trimmed.takeLast(MAX_CHARACTERS)
        val sp = tail.indexOf(' ')
        return if (sp >= 0) tail.substring(sp + 1) else tail
    }

    fun plain(text: String): String {
        var needs = false
        for (c in text) {
            if (c == '\u2019' || c == '\u2018' || c == '\u02BC' || c == '\u201C' || c == '\u201D') {
                needs = true; break
            }
        }
        if (!needs) return text
        val sb = StringBuilder(text.length)
        for (c in text) {
            sb.append(when (c) {
                '\u2019', '\u2018', '\u02BC' -> '\''
                '\u201C', '\u201D' -> '"'
                else -> c
            })
        }
        return sb.toString()
    }
}

/** Exact iOS `TypingLMBlend` parameters for forward autocorrect scoring. */
internal object TypingLMBlend {
    const val WEIGHT = 0.65
    const val CAP = 18.0
    const val VALID_MARGIN = 3.0
    const val ACCENT_MARGIN = 1.8
    const val WHOLE_WORD_SLACK = 1.8

    fun cost(hextm: Double, logProb: Double): Double =
        (1.0 - WEIGHT) * hextm + WEIGHT * min(CAP, max(0.0, -logProb))
}

/** Exact iOS `SwipeNeuralBlend` parameters for sentence-aware swipe typing. */
internal object SwipeNeuralBlend {
    const val WEIGHT = TypingLMBlend.WEIGHT
    const val MAX_BOOST = 5.0
    const val MAX_PENALTY = 3.0
    const val CANDIDATE_LIMIT = 16

    fun logProb(word: String, model: TypingModel, snapshot: TypingLMSnapshot): Double? {
        val lower = word.lowercase(Locale.ROOT)
        val index = model.index(lower)
        if (index < 0 || lower.isEmpty()) return null
        val rarity = model.unigramCost(index)
        var best = snapshot.logProb(lower, rarity)
        val cap = lower.replaceFirstChar { it.uppercase(Locale.ROOT) }
        if (cap != lower) {
            snapshot.logProb(cap, rarity)?.let { p -> best = best?.let { max(it, p) } ?: p }
        }
        val spelled = model.spellings?.of(lower)
        if (spelled != null && spelled != lower && spelled != cap) {
            snapshot.logProb(spelled, rarity)?.let { p -> best = best?.let { max(it, p) } ?: p }
        }
        if (word != lower && word != cap && word != spelled) {
            snapshot.logProb(word, rarity)?.let { p -> best = best?.let { max(it, p) } ?: p }
        }
        return best
    }

    fun rerank(candidates: List<SwipeDecoder.Candidate>, model: TypingModel, snapshot: TypingLMSnapshot?,
               personal: PersonalWords?): List<SwipeDecoder.Candidate> {
        if (snapshot == null || candidates.isEmpty()) return candidates
        val topIsCustomOwn = personal?.owns(candidates[0].text) == true && model.index(candidates[0].text.lowercase(Locale.ROOT)) < 0
        val customFloor = candidates[0].cost
        val out = ArrayList<SwipeDecoder.Candidate>(candidates.size)
        for ((idx, c) in candidates.withIndex()) {
            var cost = c.cost
            val isOwn = personal?.owns(c.text) == true
            val lp = logProb(c.text, model, snapshot)
            if (lp != null) {
                val neuralCost = min(TypingLMBlend.CAP, max(0.0, -lp))
                val rawDelta = neuralCost - c.lm
                val clamped = min(MAX_PENALTY, max(-MAX_BOOST, rawDelta))
                val delta = c.lmWeight * WEIGHT * clamped
                cost += if (isOwn) min(0.0, delta) else delta
            }
            if (topIsCustomOwn && idx > 0 && cost <= customFloor) {
                cost = customFloor + 1e-6 * idx
            }
            out.add(c.copy(cost = cost))
        }
        return out.withIndex().sortedWith(compareBy<IndexedValue<SwipeDecoder.Candidate>> { it.value.cost }.thenBy { it.index }).map { it.value }
    }
}

/** Immutable next-word probability snapshot for one left context; O(1) main-thread lookups. */
internal class TypingLMSnapshot(
    val contextKey: String,
    private val logProbs: FloatArray,
    private val tokenizer: TypingLMTokenizer,
) {
    /** ln P(word | context), combining lowercase and capitalized single-token forms via logsumexp,
     * returning null for multi-token words or overly common prefix tokens (`wholeWordSlack`). */
    fun logProb(word: String, rarity: Double? = null): Double? {
        val plain = TypingLMContext.plain(word)
        if (plain.isEmpty()) return null
        val lower = plain.lowercase(Locale.ROOT)
        val cap = lower.replaceFirstChar { it.uppercase(Locale.ROOT) }
        val idA = singleToken(plain, rarity)
        val idB = when {
            plain != lower -> singleToken(lower, rarity)
            cap != lower -> singleToken(cap, rarity)
            else -> -1
        }
        if (idA < 0 && idB < 0) return null
        if (idA >= 0 && (idB < 0 || idB == idA)) return logProbs[idA].toDouble()
        if (idB >= 0 && idA < 0) return logProbs[idB].toDouble()
        val a = logProbs[idA].toDouble()
        val b = logProbs[idB].toDouble()
        val hi = max(a, b)
        return hi + ln(1.0 + exp(min(a, b) - hi))
    }

    private fun singleToken(surface: String, rarity: Double?): Int {
        val ids = tokenizer.encodeWord(surface, startsText = false)
        if (ids.size != 1) return -1
        val id = ids[0]
        if (id < 0 || id >= logProbs.size) return -1
        if (rarity != null && rarity - tokenizer.pieceCost(id) > TypingLMBlend.WHOLE_WORD_SLACK) return -1
        return id
    }
}

/** On-device HexTypingLM-38M runner shared by the keyboard process.
 * Zero network calls, zero main-thread blocking, coalesced latest-wins boundary prefetch. */
internal object KeyboardNeuralLM {
    private const val TAG = "HexTypingLM"
    private const val MAX_SEQ = 32

    private val worker = Executors.newSingleThreadExecutor {
        Thread(it, "Hex typing LM").apply { isDaemon = true; priority = Thread.NORM_PRIORITY - 1 }
    }
    private val main = runCatching { Handler(Looper.getMainLooper()) }.getOrNull()

    private val latestSnapshot = AtomicReference<TypingLMSnapshot?>(null)
    private val pendingContext = AtomicReference<String?>(null)
    @Volatile private var prefetchQueued = false
    @Volatile private var handle = 0L
    @Volatile private var loadedPath: String? = null
    @Volatile private var tokenizer: TypingLMTokenizer? = null
    @Volatile private var failedPath: String? = null

    fun snapshot(leftContext: String): TypingLMSnapshot? {
        val key = TypingLMContext.key(leftContext)
        if (key.isEmpty()) return null
        val snap = latestSnapshot.get() ?: return null
        return if (snap.contextKey == key) snap else null
    }

    fun clearPrefetch() {
        pendingContext.set(null)
        latestSnapshot.set(null)
    }

    fun unload() {
        clearPrefetch()
        worker.execute {
            val h = handle
            handle = 0L
            loadedPath = null
            tokenizer = null
            if (h != 0L) runCatching { TypingLMNative.close(h) }
        }
    }

    fun prefetchBoundary(context: Context, leftContext: String) {
        val key = TypingLMContext.key(leftContext)
        if (key.isEmpty()) {
            clearPrefetch()
            return
        }
        if (latestSnapshot.get()?.contextKey == key) return
        val app = context.applicationContext
        pendingContext.set(key)
        if (!prefetchQueued) {
            prefetchQueued = true
            worker.execute { drainPrefetch(app) }
        }
    }

    /** Scores `ln P(candidate, then right | left)` for each candidate on the background thread,
     * calling [callback] on the main thread (or null if unavailable). */
    fun scoreClause(context: Context, left: String, candidates: List<String>, right: String,
                    callback: (Map<String, Double>?) -> Unit) {
        if (candidates.isEmpty()) { callback(null); return }
        val app = context.applicationContext
        worker.execute {
            val result = computeClause(app, left, candidates, right)
            if (main != null) main.post { callback(result) } else callback(result)
        }
    }

    private fun drainPrefetch(app: Context) {
        while (true) {
            prefetchQueued = false
            val key = pendingContext.getAndSet(null) ?: return
            if (latestSnapshot.get()?.contextKey == key) continue
            val tok = ensureLoaded(app) ?: return
            val h = handle
            if (h == 0L) return
            val encoded = tok.encode(key)
            if (encoded.isEmpty()) continue
            val maxCtx = MAX_SEQ - 1
            val start = max(0, encoded.size - maxCtx)
            val seq = if (tok.bos != null && encoded.size - start < maxCtx) {
                IntArray(1 + encoded.size - start).also {
                    it[0] = tok.bos
                    System.arraycopy(encoded, start, it, 1, encoded.size - start)
                }
            } else {
                encoded.copyOfRange(start, encoded.size)
            }
            val probs = TypingLMNative.prefetch(h, seq) ?: continue
            latestSnapshot.set(TypingLMSnapshot(key, probs, tok))
            if (pendingContext.get() == null) return
        }
    }

    private fun computeClause(app: Context, left: String, candidates: List<String>, right: String): Map<String, Double>? {
        val tok = ensureLoaded(app) ?: return null
        val h = handle
        if (h == 0L) return null
        val leftKey = TypingLMContext.key(left)
        val leftTokens = if (leftKey.isEmpty()) IntArray(0) else tok.encode(leftKey)
        val rightPlain = TypingLMContext.plain(right)
        val rightTokens = tok.encodeWord(rightPlain, startsText = false)
        if (rightTokens.isEmpty()) return null

        val scores = HashMap<String, Double>(candidates.size)
        for (cand in candidates) {
            val candPlain = TypingLMContext.plain(cand)
            val candTokens = tok.encodeWord(candPlain, startsText = leftTokens.isEmpty())
            if (candTokens.isEmpty()) continue
            val tailLen = candTokens.size + rightTokens.size
            if (tailLen >= MAX_SEQ) continue
            val maxLeft = MAX_SEQ - 1 - tailLen
            val leftStart = max(0, leftTokens.size - maxLeft)
            val keptLeft = leftTokens.size - leftStart
            val hasBos = tok.bos != null && keptLeft + tailLen < MAX_SEQ
            val totalLen = (if (hasBos) 1 else 0) + keptLeft + tailLen
            val seq = IntArray(totalLen)
            var p = 0
            if (hasBos) seq[p++] = tok.bos!!
            if (keptLeft > 0) {
                System.arraycopy(leftTokens, leftStart, seq, p, keptLeft)
                p += keptLeft
            }
            val fromPos = max(1, p)
            System.arraycopy(candTokens, 0, seq, p, candTokens.size)
            p += candTokens.size
            System.arraycopy(rightTokens, 0, seq, p, rightTokens.size)
            val score = TypingLMNative.scoreClause(h, seq, fromPos)
            if (score.isFinite()) scores[cand] = score
        }
        return scores.takeIf { it.isNotEmpty() }
    }

    private fun ensureLoaded(app: Context): TypingLMTokenizer? {
        val file: File = ModelStore.typingLm.verified(app) ?: return null
        val path = file.absolutePath
        if (handle != 0L && loadedPath == path && tokenizer != null) return tokenizer
        if (failedPath == path) return null
        val old = handle
        handle = 0L; loadedPath = null; tokenizer = null
        if (old != 0L) runCatching { TypingLMNative.close(old) }
        val h = try {
            TypingLMNative.open(path, SpeechModel.threads)
        } catch (t: Throwable) {
            Log.w(TAG, "libhextypinglm load failed: ${t.javaClass.simpleName}")
            failedPath = path
            return null
        }
        if (h == 0L) {
            failedPath = path
            return null
        }
        val bounds = TypingLMNative.tokenizerBounds(h)
        val tok = if (bounds != null && bounds.size == 2) TypingLMTokenizer.open(file, bounds[0], bounds[1]) else null
        if (tok == null) {
            TypingLMNative.close(h)
            failedPath = path
            return null
        }
        handle = h
        loadedPath = path
        tokenizer = tok
        Log.i(TAG, "HexTypingLM-38M loaded (${tok.vocabSize} tokens)")
        return tok
    }
}

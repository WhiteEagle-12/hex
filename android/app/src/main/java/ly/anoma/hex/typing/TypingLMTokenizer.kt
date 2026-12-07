package ly.anoma.hex.typing

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.text.Normalizer
import kotlin.math.ln
import kotlin.math.max

/** Byte-level BPE tokenizer reading the flat HXTK table embedded inside HexTypingLM-38M-v1-android-q8.bin.
 * Mirrors iOS `TypingLMTokenizer.swift` byte-for-byte via read-only mmap (clean file-backed pages, zero JSON parsing). */
internal class TypingLMTokenizer private constructor(private val buf: ByteBuffer, private val byteCount: Int) {
    val vocabSize: Int
    val bos: Int?
    val eos: Int?
    val pad: Int
    private val mergeCount: Int
    private val indexedCount: Int
    private val offsetsAt: Int
    private val blobAt: Int
    private val indexAt: Int
    private val keysAt: Int
    private val ranksAt: Int
    private val mergedAt: Int

    private val cacheLock = Any()
    private val wordCache = HashMap<String, IntArray>(512)

    init {
        val magic = u32(0)
        val version = u32(4)
        require(magic == MAGIC && version == VERSION) { "Invalid HXTK header" }
        val vocab = u32(8).toInt()
        val merges = u32(12).toInt()
        val blob = u32(16).toInt()
        val indexed = u32(20).toInt()
        val bosRaw = buf.getInt(24)
        val eosRaw = buf.getInt(28)
        val padRaw = buf.getInt(32)
        require(vocab in 1..(1 shl 20) && merges in 0..(1 shl 22) && indexed in 0..vocab && blob <= byteCount)
        require(padRaw in 0 until vocab)

        val offAt = HEADER_BYTES + 4 * 256
        val blAt = offAt + 4 * (vocab + 1)
        var ixAt = blAt + blob
        ixAt += (4 - ixAt % 4) % 4
        var kAt = ixAt + 4 * indexed
        kAt += (8 - kAt % 8) % 8
        val rAt = kAt + 8 * merges
        val mAt = rAt + 4 * merges
        require(mAt + 4 * merges == byteCount)
        require(u32(offAt + 4 * vocab).toInt() == blob)

        vocabSize = vocab
        mergeCount = merges
        indexedCount = indexed
        bos = bosRaw.takeIf { it in 0 until vocab }
        eos = eosRaw.takeIf { it in 0 until vocab }
        pad = padRaw
        offsetsAt = offAt
        blobAt = blAt
        indexAt = ixAt
        keysAt = kAt
        ranksAt = rAt
        mergedAt = mAt
    }

    private fun u32(offset: Int): Long = buf.getInt(offset).toLong() and 0xFFFF_FFFFL

    fun encode(text: String): IntArray {
        if (text.isEmpty()) return IntArray(0)
        val normalized = Normalizer.normalize(text, Normalizer.Form.NFC)
        if (normalized.isEmpty()) return IntArray(0)
        val out = ArrayList<Int>(normalized.length / 3 + 4)
        for (match in PIECES.findAll(normalized)) {
            if (match.value.isNotEmpty()) encodePiece(match.value.toByteArray(Charsets.UTF_8), out)
        }
        return IntArray(out.size) { out[it] }
    }

    fun encodeWord(word: String, startsText: Boolean = false): IntArray {
        if (word.isEmpty()) return IntArray(0)
        val key = (if (startsText) "\u0000" else " ") + word
        synchronized(cacheLock) { wordCache[key]?.let { return it } }
        val normalized = Normalizer.normalize(word, Normalizer.Form.NFC)
        val surface = if (startsText) normalized else " $normalized"
        val out: IntArray = if (normalized.all(Character::isLetter)) {
            val list = ArrayList<Int>(4)
            encodePiece(surface.toByteArray(Charsets.UTF_8), list)
            IntArray(list.size) { list[it] }
        } else {
            encode(surface)
        }
        synchronized(cacheLock) {
            if (wordCache.size >= CACHED_WORDS) wordCache.clear()
            wordCache[key] = out
        }
        return out
    }

    /** Natural log of token [id]'s rank among learned merges (exact match to iOS `TypingLMTokenizer.pieceCost`). */
    fun pieceCost(id: Int): Double = ln(max(1, id - (vocabSize - mergeCount) + 1).toDouble())

    private fun encodePiece(piece: ByteArray, out: MutableList<Int>) {
        if (piece.isEmpty()) return
        val whole = indexOf(piece)
        if (whole >= 0) {
            out.add(whole)
            return
        }
        val ids = IntArray(piece.size)
        var count = 0
        for (b in piece) {
            val id = buf.getInt(HEADER_BYTES + 4 * (b.toInt() and 0xFF))
            if (id != MISSING) ids[count++] = id
        }
        while (count >= 2) {
            var bestRank = Long.MAX_VALUE
            var bestAt = -1
            var bestMerged = 0
            for (i in 0 until count - 1) {
                val found = findMerge(ids[i], ids[i + 1])
                if (found >= 0) {
                    val rank = u32(ranksAt + 4 * found)
                    if (rank < bestRank) {
                        bestRank = rank
                        bestAt = i
                        bestMerged = buf.getInt(mergedAt + 4 * found)
                    }
                }
            }
            if (bestAt < 0) break
            ids[bestAt] = bestMerged
            for (j in bestAt + 1 until count - 1) ids[j] = ids[j + 1]
            count--
        }
        for (i in 0 until count) out.add(ids[i])
    }

    private fun indexOf(piece: ByteArray): Int {
        var lo = 0
        var hi = indexedCount
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            val id = buf.getInt(indexAt + 4 * mid)
            val start = buf.getInt(offsetsAt + 4 * id)
            val end = buf.getInt(offsetsAt + 4 * (id + 1))
            val len = end - start
            val cmp = compareBytes(blobAt + start, len, piece)
            if (cmp == 0) return id
            if (cmp < 0) lo = mid + 1 else hi = mid
        }
        return -1
    }

    private fun compareBytes(bufOffset: Int, bufLen: Int, piece: ByteArray): Int {
        val shared = minOf(bufLen, piece.size)
        for (i in 0 until shared) {
            val a = buf.get(bufOffset + i).toInt() and 0xFF
            val b = piece[i].toInt() and 0xFF
            if (a != b) return a - b
        }
        return bufLen - piece.size
    }

    private fun findMerge(left: Int, right: Int): Int {
        val key = (left.toLong() shl 32) or (right.toLong() and 0xFFFF_FFFFL)
        var lo = 0
        var hi = mergeCount
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            val found = buf.getLong(keysAt + 8 * mid)
            if (found == key) return mid
            if (java.lang.Long.compareUnsigned(found, key) < 0) lo = mid + 1 else hi = mid
        }
        return -1
    }

    companion object {
        private const val MAGIC = 0x4B54_5848L  // "HXTK"
        private const val VERSION = 1L
        private const val HEADER_BYTES = 40
        private const val MISSING = -1
        private const val CACHED_WORDS = 4096
        private val PIECES = Regex("""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\t\n\u000B\f\r\u0085\p{Z}\p{L}\p{N}]+|[\t\n\u000B\f\r\u0085\p{Z}]+""")

        fun open(file: File, offset: Long, size: Long): TypingLMTokenizer? = runCatching {
            RandomAccessFile(file, "r").use { raf ->
                val mapped = raf.channel.map(FileChannel.MapMode.READ_ONLY, offset, size)
                mapped.order(ByteOrder.LITTLE_ENDIAN)
                TypingLMTokenizer(mapped, size.toInt())
            }
        }.getOrNull()
    }
}

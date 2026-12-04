package brbp.data;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class LoadersTest {

    static final Path CP4IM = Path.of("data/cp4im");

    @Test
    void cp4imZoo() throws IOException {
        Path f = CP4IM.resolve("zoo-1.txt");
        assumeTrue(Files.exists(f), "data/cp4im not available");
        Dataset d = Loaders.cp4im(f);
        assertEquals(101, d.nbRows());
        assertEquals(36, d.nbColumns());
        assertEquals(41, d.nbPositive(), "41 mammals");
        assertEquals("mammal", d.positiveClass());
        assertEquals("hair = true", d.column(1));
        // first transaction: 1 2 4 7 8 10 13 15 17 19 20 22 26 30 32 35, class 1
        assertEquals(1, d.cat(1, 0));
        assertEquals(0, d.cat(0, 0));
        assertTrue(d.positive(0));
    }

    @Test
    void cp4imHeartUnescapesQuotes() throws IOException {
        Path f = CP4IM.resolve("heart-cleveland.txt");
        assumeTrue(Files.exists(f), "data/cp4im not available");
        Dataset d = Loaders.cp4im(f);
        assertEquals(296, d.nbRows());
        assertEquals(95, d.nbColumns());
        assertEquals("age = '(-inf-42.5]'", d.column(0));
        // every transaction holds exactly one item of each binary pair "age <= c" / "age > c"
        for (int r = 0; r < d.nbRows(); r++) {
            assertEquals(1, d.cat(0, r) + d.cat(1, r));
        }
    }

    @Test
    void csvWithQuotesAndMissingValues(@TempDir Path dir) throws IOException {
        Path f = dir.resolve("toy.csv");
        Files.writeString(f, """
                "x","color","y"
                1.5,"red",yes
                ?,"dark, blue",no
                3,red,yes
                """);
        Dataset d = Loaders.csv(f, "y", "yes");
        assertEquals(3, d.nbRows());
        assertEquals(2, d.nbColumns());
        assertTrue(d.isNumeric(0));
        assertTrue(Double.isNaN(d.num(0, 1)));
        assertFalse(d.isNumeric(1));
        assertArrayEquals(new String[]{"red", "dark, blue"}, d.categories(1));
        assertArrayEquals(new boolean[]{true, false, true}, d.labels());
    }

    @Test
    void stratifiedFoldsArePartitionsWithBalancedClasses() {
        Dataset d = brbp.data.Synthetic.planted(103, 0, 4);
        int[] fold = d.stratifiedFolds(5, 1);
        int[] pos = new int[5];
        int[] all = new int[5];
        for (int r = 0; r < d.nbRows(); r++) {
            all[fold[r]]++;
            pos[fold[r]] += d.positive(r) ? 1 : 0;
        }
        for (int f = 0; f < 5; f++) {
            assertTrue(Math.abs(all[f] - d.nbRows() / 5.0) <= 2);
            assertTrue(Math.abs(pos[f] - d.nbPositive() / 5.0) <= 1);
            assertEquals(d.nbRows(), Dataset.rowsOfFold(fold, f, true).length + Dataset.rowsOfFold(fold, f, false).length);
        }
    }
}

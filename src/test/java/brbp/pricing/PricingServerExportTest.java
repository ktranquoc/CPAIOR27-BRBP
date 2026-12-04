package brbp.pricing;

import brbp.cover.MonotoneLiteral;
import brbp.data.CutStrategy;
import brbp.data.Dataset;
import brbp.data.Loaders;
import brbp.data.Vocabulary;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * {@code PricingServer export}: the item matrix given to itemset learners has one item per literal and parameter value,
 * present exactly when the literal with that parameter holds, and the exported CSV reloads to the same data and the
 * same vocabulary.
 */
class PricingServerExportTest {

    @Test
    void itemsAreTheParameterisedLiterals(@TempDir Path dir) throws Exception {
        Path csv = dir.resolve("planted.csv");
        Path items = dir.resolve("planted.txt");
        PricingServer.main(new String[]{"export", "--synth", "--rows", "60", "--noise", "0.1", "--seed", "3", "--views",
                "numeric", "--negations", "--relations", "--cuts", "boundary", "--csv", csv.toString(), "--out",
                items.toString()});
        Dataset d = Loaders.csv(csv, "class", "1");
        Vocabulary voc = Vocabulary.attributes(d, d.allRows(), CutStrategy.boundary(), true)
                .concat(Vocabulary.relations(d, d.allRows(), Vocabulary.numericPairs(d), new double[]{1},
                        CutStrategy.boundary()));
        MonotoneLiteral[] lits = voc.literals(d, d.allRows());
        List<String> lines = Files.readAllLines(items);
        int nbItems = 0;
        while (!lines.get(nbItems).equals("@data")) {
            nbItems++;
        }
        int expectedItems = 0;
        for (MonotoneLiteral l : lits) {
            expectedItems += l.top();
        }
        assertEquals(expectedItems, nbItems, "one item per literal and value below top");
        assertEquals(d.nbRows(), lines.size() - nbItems - 1);
        for (int e = 0; e < d.nbRows(); e++) {
            String[] tok = lines.get(nbItems + 1 + e).trim().split(" ");
            Set<Integer> present = new HashSet<>();
            for (int i = 0; i < tok.length - 1; i++) {
                present.add(Integer.parseInt(tok[i]));
            }
            assertEquals(d.positive(e) ? "1" : "0", tok[tok.length - 1], "class of row " + e);
            List<Integer> expected = new ArrayList<>();
            int item = 0;
            for (MonotoneLiteral l : lits) {
                for (int v = 0; v < l.top(); v++, item++) {
                    if (l.covers(e, v)) {
                        expected.add(item);
                    }
                }
            }
            assertEquals(new HashSet<>(expected), present, "items of row " + e);
        }
    }
}

package brbp;

import brbp.cover.CoverData;
import brbp.cover.DNFCover;
import brbp.data.Dataset;
import brbp.data.Loaders;
import brbp.data.Vocabulary;
import org.chocosolver.solver.Model;
import org.chocosolver.solver.Solution;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** The usage example of README.md, kept executable. */
class ReadmeExampleTest {

    @Test
    void readmeExampleRuns() throws IOException {
        Path f = Path.of("data/cp4im/hepatitis.txt");
        assumeTrue(Files.exists(f), "data/cp4im not available");
        Dataset d = Loaders.cp4im(f);
        Vocabulary voc = Vocabulary.cp4imChains(d, false);
        CoverData data = voc.coverData(d, d.allRows()).mergeDuplicates();

        Model model = new Model();
        DNFCover.Vars x = DNFCover.vars(model, data, 2, true, false);
        DNFCover.global(data, x).post();
        model.arithm(x.neg(), "<=", 3).post();
        model.setObjective(Model.MAXIMIZE, x.pos());
        model.getSolver().limitTime("20s");
        Solution s = model.getSolver().findOptimalSolution(x.pos(), Model.MAXIMIZE);
        assertNotNull(s);
        assertTrue(s.getIntVal(x.neg()) <= 3);
        assertTrue(s.getIntVal(x.pos()) > 0);
    }
}

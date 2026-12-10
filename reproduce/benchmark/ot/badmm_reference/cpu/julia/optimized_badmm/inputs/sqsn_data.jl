using DelimitedFiles
# convert an images to a probability distribution
function image_2_prob(s::String)
    img = readdlm(s, ',', Float64)
    p = vec(img)
    p ./= sum(p)
    return p 
end

# compute Eculidean distances cost matrix
function euclidean_dist_cost(m1::Int, n1::Int, m2::Int, n2::Int)
    c = zeros(Float64, m1*n1, m2*n2)
    for i1 = 1:m1 
        i1m1 = m1*(i1-1)
        for j1 = 1:n1 
            i = i1m1 + j1 
            for i2 = 1:m2 
                i2m2 = m2*(i2-1)
                for j2 = 1:n2
                    j = i2m2 + j2 
                    c[i,j] = (i1 - i2)^2 + (j1 - j2)^2
                end
            end
        end
    end
    return c
end

function load_sqsn_case(img_size::Int, img_1::String, img_2::String)

    p1 = image_2_prob(img_1)
    p2 = image_2_prob(img_2)
    idx1 = findall(i -> i > 1e-14, p1)
    idx2 = findall(i -> i > 1e-14, p2)
    p1 = p1[idx1]
    p2 = p2[idx2]

    p1 ./= sum(p1)
    p2 ./= sum(p2) 

    c = euclidean_dist_cost(img_size, img_size, img_size, img_size)
    c = c[idx1, idx2]
    c ./= maximum(c)

    return (C=c, a=p1, b=p2, rows=idx1, columns=idx2)
end
